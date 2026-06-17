import h5py
from pathlib import Path

h5 = h5py.File('datasets/fasta_files/orthodb_v12/hdf5_3x30_mammalia.h5', 'r')
boards = h5['alignments'][:]
out_dir = Path('datasets/fasta_files/orthodb_v12/fasta_3x30_mammalia')
out_dir.mkdir(exist_ok=True)

# Decoder: int -> nucleotide (deve combaciare con il tuo config)
int_to_char = {0:'P', 1:'A', 2:'T', 3:'C', 4:'G', 5:'-', 6:'N'}

for i, board in enumerate(boards):
    lines = []
    for seq in board:
        chars = ''.join(int_to_char.get(x, 'N') for x in seq)
        lines.append(chars)
    fasta = '\n'.join(f'>{i}_row{j}\n{lines[j]}' for j in range(len(lines)))
    (out_dir / f'board_{i}.fasta').write_text(fasta)