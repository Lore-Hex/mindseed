# Mindseed Pocket

Offline demonstration, not the confidential MS-50M service. Contains source and
original sample text, no trained weights, executable, package installer or network
client. No private personalization. A local machine is not a TEE.

Build the ZIP from a trusted checkout with
`python -I -S -B scripts/build_portable.py pocket.zip`. Keep both printed hashes
separate from the drive. Before opening an unfamiliar copy, check the ZIP
against the trusted zip_sha256 (Get-FileHash on Windows, shasum -a 256 on Mac,
sha256sum on Linux). Do not trust hashes supplied by an unknown drive.

After extracting, work in the Mindseed directory. Replace PIN with the trusted
books_sha256. With Python 3.10+ and no installed packages:

    python -I -S -B reader.py PIN "what is solar noon"

The reader checks every book, then quotes whole matching lines with zero-based
UTF-8 byte offsets (end exclusive). Empty excerpts mean no literal match.
It works before, during or after training. Use python3 or py -3 as needed.

Optional: train the tiny next-byte network in RAM in a second terminal.
Compile locally into a trusted, writable folder, not onto a shared drive.
On macOS or Linux, from a local copy:

    cc -O2 -std=c99 train.c -lm -o train
    python3 -I -B -S reader.py PIN | ./train "The signal word at Copper Cove is "

Windows in a Visual Studio Developer Command Prompt (cmd.exe):

    cl /O2 /std:c11 train.c
    py -3 -I -B -S reader.py PIN | train.exe "The signal word at Copper Cove is "

The compiler and Python are not bundled. The C program can also run alone
with verified text on standard input (1-65536 bytes). It prints training
loss and a short greedy ASCII continuation, then exits without saving weights.
This deliberately small demonstration learns patterns, not reliable facts.
It does not read the reference books or affect the verified excerpts.
