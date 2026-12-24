# llama.cpp Reference Baselines (Step 1)

- **Date (UTC):** 2026-12-24T12:14:47Z
- **Machine:** Apple M5 Pro (Mac17,16), 64 GiB RAM, macOS 27.0.1
- **Reference Engine:** llama.cpp a1798ca
- **Model:** NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf (UD-Q4_K_XL, native MXFP4 experts)
- **Flags:** `-cmoe --moe-cache-mib 24576 -ctk q8_0 -ctv q8_0 -fa on -c 8192 -b 2048 -ub 1024`

## Base decode (no MTP, temp=0, n=128)
```
model      : /Volumes/skeggsdrive/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
ftype      : MXFP4 MoE
modalities : text

available commands:
  /exit or Ctrl+C     stop or exit
  /regen              regenerate the last response
  /clear              clear the chat history
  /read <file>        add a text file
  /glob <pattern>     add text files using globbing pattern



> Explain lock-free SPSC ring buffers in C11 with acquire/release memory ordering, cache-line padding to prevent false sharing, power-of-two masking, wrap-around arithmetic, and write a clean complete header implementation with a unit test.

[Start thinking]

I need craft response explaining lock-free SPSC ring buffers C11 acquire/release, cache-line padding false sharing, power-of-two masking, wrap-around arithmetic, clean complete header implementation with unit test. Should think deeply correctness. Should provide code header and test. Should decide design.

I need explain single producer single consumer, lock-free (actually wait-free? SPSC ring buffer operations bounded, no blocking; lock-free in general). Use C11 atomics, acquire/release. Cache line padding alignas perhaps C11 _Alignas(64) or alignas from stdalign.h. Should portable cache line size issue: 64 typical

[ Prompt: 3.2 t/s | Generation: 7.6 t/s ]


Exiting...
```

## Speculative decode (MTP Q8_0, temp=0, n=128)
```
██ ██ ▀█▄██ ██ ██ ██ ▀█▄██ ██ ▀████ ████▀ ████▀
                                    ██    ██
                                    ▀▀    ▀▀

build      : b1-a1798ca
model      : /Volumes/skeggsdrive/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
ftype      : MXFP4 MoE
modalities : text

available commands:
  /exit or Ctrl+C     stop or exit
  /regen              regenerate the last response
  /clear              clear the chat history
  /read <file>        add a text file
  /glob <pattern>     add text files using globbing pattern



> Explain lock-free SPSC ring buffers in C11 with acquire/release memory ordering, cache-line padding to prevent false sharing, power-of-two masking, wrap-around arithmetic, and write a clean complete header implementation with a unit test.

[Start thinking]

I need craft response explaining lock-free SPSC ring buffers C11 acquire/release, cache-line padding false sharing, power-of-two masking, wrap-around arithmetic, clean complete header implementation with unit test. Should think deeply correctness. Should provide code header and test. Should decide design.

I need explain single producer single consumer, lock-free (actually wait-free? SPSC ring buffer operations bounded, no blocking; lock-free in general). Use C11 atomics, acquire/release. Cache line padding alignas perhaps C11 _Alignas(64) or alignas from stdalign.h. Should portable cache line size issue: 64 typical

[ Prompt: 4.4 t/s | Generation: 7.9 t/s ]


Exiting...
```
