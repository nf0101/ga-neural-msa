import torch
from torch.distributions import Categorical

from ppo_grpo.agent.interfaces import IMSAOutputAdapter


class CategoricalGapAdapter(IMSAOutputAdapter):
    """
    An adapter that models gap insertion as a discrete Categorical distribution.

    For every decision slot (i.e., every position in the board) the policy
    network outputs `max_gaps + 1` logits, corresponding to the integer
    actions {0, 1, ..., max_gaps}. A `Categorical` distribution is built
    directly from these logits, so `log_prob` is computed in the same
    discrete space where the action is actually executed by the environment.

    This is the canonical formulation used in the GRPO paper
    (Shao et al. 2024, DeepSeekMath) and avoids the continuous/discrete
    log-probability mismatch that affects Gaussian-based adapters when the
    sampled float is rounded before being passed to the environment.

    Padding handling
    ----------------
    When `attention_mask` is provided, positions flagged as padding
    (mask == False) are forced to a deterministic Dirac on action 0
    ("no gap"). This is done with additive masking on the logits:
    logit[0] is left untouched while logit[1..max_gaps] is set to a very
    large negative value, making the softmax collapse to a one-hot on 0.

    The rationale mirrors `GaussianGapAdapter`, which forces `mu=0` and
    `std -> 0` on padding. The consequence is that:
      * `sample()` always returns 0 on padding;
      * `log_prob(sample())` on padding is ~0 (i.e., log(1));
      * the loss is not polluted by padding even if the trainer forgets
        to mask it explicitly.

    Output dimension: `max_gaps + 1` per slot.
    """

    # A large (but finite) negative number used to suppress forbidden classes
    # without producing NaNs in log-softmax. float32 safe.
    _PADDING_NEG_INF: float = -1.0e9

    def __init__(self, max_gaps: int):
        """
        Args:
            max_gaps: Maximum number of gaps the policy can insert in a single
                slot. The resulting action space has cardinality `max_gaps + 1`
                (the `+1` accounts for the "no gap" action).

        Raises:
            ValueError: If `max_gaps` is not a positive integer.
        """
        if not isinstance(max_gaps, int) or max_gaps < 1:
            raise ValueError(
                f"max_gaps must be a positive integer, got {max_gaps!r}"
            )
        self.max_gaps = max_gaps

    # ------------------------------------------------------------------ #
    # Interface: logit_dim
    # ------------------------------------------------------------------ #
    @property
    def logit_dim(self) -> int:
        """
        Number of logits per decision slot.

        For `max_gaps = 5` this returns 6, matching the example in the
        `IMSAOutputAdapter` contract.
        """
        return self.max_gaps + 1

    # ------------------------------------------------------------------ #
    # Interface: logits_to_dist
    # ------------------------------------------------------------------ #
    def logits_to_dist(
        self,
        logits: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> Categorical:
        """
        Build a Categorical distribution from the raw policy logits.

        Args:
            logits: Tensor of shape (Batch, Rows, Len, logit_dim) with the
                unnormalized scores produced by the Actor's head.
            attention_mask: Optional boolean tensor of shape (Batch, Rows, Len).
                `True` marks valid positions, `False` marks padding. When
                provided, padding positions are forced to a Dirac on class 0.

        Returns:
            A `torch.distributions.Categorical` of batch shape
            (Batch, Rows, Len). Sampling yields an integer tensor of the
            same shape in the range [0, max_gaps].

        Raises:
            ValueError: If `logits` does not have 4 dimensions or the last
                dimension is not `logit_dim`.
        """
        if logits.dim() != 4:
            raise ValueError(
                f"logits must have 4 dims (B, R, L, logit_dim), "
                f"got shape {tuple(logits.shape)}"
            )
        if logits.size(-1) != self.logit_dim:
            raise ValueError(
                f"Expected last dim == {self.logit_dim} "
                f"(max_gaps + 1), got {logits.size(-1)}"
            )

        if attention_mask is not None:
            logits = self._apply_padding_mask(logits, attention_mask)

        # Categorical(logits=...) internally normalizes via log-softmax, so
        # passing raw (possibly masked) logits is numerically stable.
        return Categorical(logits=logits)

    # ------------------------------------------------------------------ #
    # Interface: decode
    # ------------------------------------------------------------------ #
    def decode(self, actions: torch.Tensor) -> list[list[list[int]]]:
        """
        Convert a tensor of sampled integer actions into the nested list
        format consumed by the Environment.

        Because `Categorical.sample()` already returns integers in
        [0, max_gaps], no rounding, ReLU, or clamping is needed.

        Args:
            actions: Integer tensor of shape (Batch, Rows, Len).

        Returns:
            A list of `Batch` matrices, each a list of `Rows` sequences, each
            a list of `Len` gap counters (Python ints).

        Raises:
            ValueError: If `actions` is not 3-dimensional.
        """
        if actions.dim() != 3:
            raise ValueError(
                f"actions must have 3 dims (B, R, L), "
                f"got shape {tuple(actions.shape)}"
            )
        # .long() is a no-op when the tensor is already Long but keeps the
        # contract explicit against callers that might pass Int32/Float.
        return actions.detach().cpu().long().tolist()

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _apply_padding_mask(
        self,
        logits: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Collapse the Categorical distribution on padding positions to a
        Dirac on class 0 ("no gap").

        Implementation detail: we add a large negative value to the logits
        of classes 1..max_gaps on padding positions, leaving class 0 at its
        original value. After softmax, class 0 absorbs effectively all the
        probability mass on those positions.

        We intentionally do NOT zero-out class 0's logit as well; leaving
        it untouched preserves the absolute scale and keeps the log-softmax
        well-behaved (log_prob(0) on padding is ~0, not ~-inf).

        Args:
            logits: (B, R, L, logit_dim) raw logits.
            attention_mask: (B, R, L) boolean, True = valid.

        Returns:
            Logits with padding positions modified in-place on a new tensor.
        """
        if attention_mask.shape != logits.shape[:-1]:
            raise ValueError(
                f"attention_mask shape {tuple(attention_mask.shape)} "
                f"is incompatible with logits shape {tuple(logits.shape)}"
            )

        # Build an additive penalty of shape (B, R, L, logit_dim).
        # The penalty is 0 on valid positions and on class 0 everywhere;
        # it is `_PADDING_NEG_INF` on classes 1..max_gaps of padding positions.
        padding_positions = ~attention_mask  # True where invalid
        class_is_non_zero = torch.arange(
            self.logit_dim, device=logits.device
        ).gt(0)  # bool vector: [False, True, True, ...]

        # Shape-align: (1, 1, 1, logit_dim)
        class_is_non_zero = class_is_non_zero.view(1, 1, 1, -1)
        # Shape-align: (B, R, L, 1)
        padding_positions = padding_positions.unsqueeze(-1)

        # Penalty active iff (position is padding) AND (class != 0)
        penalty_mask = padding_positions & class_is_non_zero

        # Return a new tensor so we don't mutate caller state.
        return logits.masked_fill(penalty_mask, self._PADDING_NEG_INF)