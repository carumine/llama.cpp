# Z6 llama.cpp extensions

This branch contains the Z6 experimental extensions to llama.cpp. It starts from
`76559a2ae2a098a09386e04b0a36d6bce6d0f2d7` in `ggml-org/llama.cpp`; the MIT
license is unchanged.

The changes were developed for a machine with two CPUs, two 12 GB GPUs, and
experts kept in host RAM. They are model- and hardware-specific optimizations,
not upstream generic features. The `nemochonk` model graph, MoE cache, CPU
expert kernels, CUDA kernels, speculative drafting, image support, and server
integration are included.

## Environment variables

This table lists every `LLAMA_Z6_*` and `GGML_Z6_*` variable read by the added
code. Defaults and effects come from the source. `off` means unset, empty, or
zero according to the individual check; `exact 1` means that only the string
`1` enables the path. Some switches also require the hardware, model, or
companion variables described in the source.

| Variable | Default | Effect |
|---|---|---|
| `GGML_Z6_F32_BF16` | off | Read eligible F32 weights as BF16 when their low bits are zero; exact `1`. |
| `GGML_Z6_DELTA_BLOCCHI` | off | Use the blocked GDN kernel for eligible reading batches; exact `1` selects the best form, or `16x128`, `16x64x2`, `16x32x2`, `16x32x4` for tests. |
| `GGML_Z6_HOST_DIRETTA` | off | Execute host calls directly on the CUDA runtime thread; exact `1`, or host signals enabled. |
| `GGML_Z6_HOST_PRIMA` | off | Queue host inputs of a split before device inputs; exact `1`. |
| `GGML_Z6_HOST_SEGNALI` | off | Exchange host/device signals through host memory; exact `1`. |
| `GGML_Z6_HOST_TEMPI` | off | Collect and print host-call and layer timing statistics; exact `1`. |
| `GGML_Z6_INDEXER_TESSERA` | off | Use the tiled indexer kernel for batches of one to four tokens; nonzero. |
| `GGML_Z6_LANCI_SERVITI` | off | Serve pending host calls while graphs are launched; exact `1`. |
| `GGML_Z6_MMID_ATTIVAZIONE` | original mode (0) | Choose who quantizes `src1` in `mul_mat_id`: `privata` or `una`. |
| `GGML_Z6_MOE_RIGHE` | 0 (original 2-row path) | Rows per MoE kernel block; accepts 4, 8, or 16. |
| `GGML_Z6_OFFLOAD_ATTIVAZIONI` | off | Keep an operation with host weights on the backend holding its activations; nonzero. |
| `GGML_Z6_PRECARICA` | 0 (off) | Number of host weight copies kept alive together for early loading; only with one scheduler copy, capped by the implementation. |
| `GGML_Z6_PRECARICA_MIN` | 512 | Minimum token count for early loading; values greater than zero are used. |
| `GGML_Z6_RAM_NODI` | 0 (off) | Place large host buffers on NUMA nodes in chunks of N KiB; the chunk must be a multiple of the page size. |
| `GGML_Z6_SYNC_LEGGERA` | off | Use an event instead of waiting for the whole stream after asynchronous host copies; nonzero. |
| `GGML_Z6_TAGLIO_CUSTOM` | off | End a split after the last node read by a custom op on another backend; nonzero. |
| `LLAMA_Z6_ANTICOPIA` | 0 | Bitmask for copied-reasoning guard: 1 closes, 4 deviates, 8 trims, 16 compresses repeated actions. |
| `LLAMA_Z6_ANTICOPIA_CHIUSURA` | built-in closing phrase below | Phrase used before closing copied reasoning. |
| `LLAMA_Z6_ANTICOPIA_DEVIAZIONI` | 1 | Number of deviations before closing; integer 1–1000. |
| `LLAMA_Z6_ANTICOPIA_FINESTRA` | 512 | Number of recent reasoning tokens examined; integer 32–8192. |
| `LLAMA_Z6_ANTICOPIA_MESSAGGIO` | built-in deviation phrase below | Phrase inserted during deviation. |
| `LLAMA_Z6_ANTICOPIA_NOTA` | built-in note below | Note added to the last retained repeated action; `{n}` is replaced by the count. |
| `LLAMA_Z6_ANTICOPIA_QUOTA` | 0.0 | Minimum copied fraction before trimming; 0.0–1.0. |
| `LLAMA_Z6_ANTICOPIA_RESTO` | 0 | Minimum words left before emptying a trimmed reasoning block; 0–1000. |
| `LLAMA_Z6_ANTICOPIA_RIPETUTE` | 2 | Number of repeated action/result pairs retained; 1–1000. |
| `LLAMA_Z6_ANTICOPIA_SOGLIA` | 0.9 | Copied fraction that triggers the guard; 0.1–1.0. |
| `LLAMA_Z6_ATTN_RADA` | off | Let attention read only cells selected by the indexer; nonzero. |
| `LLAMA_Z6_BOZZA_SOGLIE` | 0.0,0.0 (disabled) | Pair `keep,go_on` of probability thresholds for draft tokens. |
| `LLAMA_Z6_BOZZA_SOLO_KV` | off | Store only keys and values for draft batches without outputs; nonzero. |
| `LLAMA_Z6_BOZZA_SOTTO_TESTA` | off | Process the draft batch before waiting for target logits; nonzero. |
| `LLAMA_Z6_CACHE_QUOTE` | empty (tensor split or free-memory split) | Comma-separated positive cache budget shares, one per model device. |
| `LLAMA_Z6_CALDI_COPPIE` | `0,3,7,11,15,19,23,27` | Rows copied for one, two, ... tokens with hot experts. |
| `LLAMA_Z6_CALDI_LETTURA` | off | Compute hot experts of large batches on the helper device while the CPU computes the others; exact `1`. |
| `LLAMA_Z6_CALDI_ADATTA` | off | Adapt hot experts between large prompt blocks; requires `LLAMA_Z6_CALDI_LETTURA=1`; exact `1`. |
| `LLAMA_Z6_CANDIDATI` | 0 (off) | With a divided head, send only candidates that can enter top-k; nonzero. Value 2 also enables comparison tests in sampling. |
| `LLAMA_Z6_CATENA` | 0 | Draft chaining level, clamped to 0–2: one draft graph, and at level 2 the target can start before the host knows the tokens. |
| `LLAMA_Z6_CKPT_IMMAGINE` | off | Keep a checkpoint after an image so the next turn does not encode it again; nonzero. |
| `LLAMA_Z6_COSTO_FISSO` | off | Reuse pinned checkpoint buffers and shorten prompt sampler replay; exact `1`. |
| `LLAMA_Z6_DENSE_DIVISE` | 0 | Bitmask of work divided between devices: 1 recurrent keys, 2 output-head rows, 4 dense blocks, 8 shared experts, 16 hot experts, 32 early values, 64 other-attention queries. |
| `LLAMA_Z6_EMBD_SCHEDA` | off | Let the device read token embeddings for small batches; nonzero, or automatically with `LLAMA_Z6_CATENA=2`. |
| `LLAMA_Z6_ESPERTI_A_PEZZI` | off | Dynamic work sharing between CPU expert threads instead of fixed shares; exact `1`. |
| `LLAMA_Z6_ESPERTI_CALDI` | empty (off) | File listing experts to keep on each device, by layer and device. |
| `LLAMA_Z6_ESPERTI_CORSIE` | off | Store `up` expert matrices in the lane layout used by the CPU kernel; exact `1`. |
| `LLAMA_Z6_ESPERTI_CPU` | 0 (off) | Number of threads for large-batch experts on the CPU; requires supported AVX-512 instructions. |
| `LLAMA_Z6_ESPERTI_GEN` | 0 (off) | Number of threads for generation experts on the CPU; requires supported AVX-512 instructions. |
| `LLAMA_Z6_ESPERTI_GEN_TUTTI` | off | Compute all experts of small batches on the CPU; exact `1`, positive `LLAMA_Z6_ESPERTI_GEN`, and supported CPU instructions. |
| `LLAMA_Z6_ESPERTI_SPARSI` | off | Keep down matrices by neuron and read only active neurons; exact `1` with CPU-expert prerequisites. |
| `LLAMA_Z6_ESPERTI_TRACCIA` | empty (off) | Append a binary trace of experts used by each CPU call. |
| `LLAMA_Z6_FLUSSI_UNITI` | off | Fuse the stream update and reads between model blocks; exact `1`. |
| `LLAMA_Z6_GDP_LETTURA` | off | Prepare the delta-net inputs and convolution state without joining the q, k and v products, and fuse the output closing; exact `1`. |
| `LLAMA_Z6_GDP_UNITO` | off | Fuse a block of the recurrent attention into one operation; exact `1`. |
| `LLAMA_Z6_GRAFI_PICCOLI` | 0 (off) | Keep a prepared graph for each token count up to N. |
| `LLAMA_Z6_IMMAGINI_PRONTE` | 0 (off) | Cache preprocessed images up to N MiB, keyed by file hash. |
| `LLAMA_Z6_INDEXER_LISTA` | off | Pass the indexer cell list to attention in one operation; nonzero. |
| `LLAMA_Z6_INDICE_LETTURA` | off | Read ordered cells without the dense indexer mask, with tensor-core scores and grouped tokens; exact `1` sums the high and low F16 query parts, exact `2` uses only the high part. |
| `LLAMA_Z6_INSTRADA_PRIMA` | off | Look up experts before attention and the shared expert; nonzero. |
| `LLAMA_Z6_LIVELLI_ALTERNATI` | off | Alternate MoE layers across GPUs instead of contiguous blocks; nonzero. |
| `LLAMA_Z6_LETTURA_SPARSA` | off | Two-phase NUMA reading and active-neuron down for up to 3 tokens; exact `1`; sparse down needs the existing sparse layout, NUMA split needs the node map; fused sparse down is limited to batches up to 64 tokens. |
| `LLAMA_Z6_LOOKUP_GRAFO_MULTI` | off | Serve cached layers on multiple devices through the graph host path; exact `1`. |
| `LLAMA_Z6_MASCHERA_VELOCE` | 0 (off) | Build the causal mask from positions for one sequence; mode 2 also compares the original mask in tests. |
| `LLAMA_Z6_MESCOLA_PRIMA` | off | Compute the part of a layer that does not need experts before waiting for them; exact `1`. |
| `LLAMA_Z6_MESSAGGI_UNITI` | off | Send peer messages with the kernels that compute them; exact `1`. |
| `LLAMA_Z6_MMPROJ_RAM` | off | Keep vision-projector weights in pinned host memory and use a GPU only while encoding; nonzero. |
| `LLAMA_Z6_MTP_CACHE_MIB` | 0 (off) | Give the draft context its own MoE cache of N MiB. |
| `LLAMA_Z6_MTP_TESTA_CONDIVISA` | off | Let a head-only draft reuse the target's embedding and output tensors; nonzero. |
| `LLAMA_Z6_PASSO_SVELTO` | off | Avoid queue yields and unnecessary sampler copies in short steps; nonzero. |
| `LLAMA_Z6_POSTI` | empty (no fixed seats) | Fixed CPU seats `a,b` for the graph thread and device-answer thread. |
| `LLAMA_Z6_PRESTITO_POSTI` | `INT32_MAX` (no explicit cap) | Maximum borrowed MoE-cache slots per device; positive N is a cap. |
| `LLAMA_Z6_PRODOTTI_UNITI` | off | Fuse products with the same input into one operation; exact `1`. |
| `LLAMA_Z6_RIGHE_H` | output device | Device name that keeps hidden-state rows for the MTP draft; empty or `0` disables it. |
| `LLAMA_Z6_RITORNO` | no override | Allow n-gram drafters before a draft model to reject up to N tokens without a checkpoint. |
| `LLAMA_Z6_SCELTA_SQUADRA` | off | Let expert threads compute maxima of 64-logit blocks for selection; nonzero. |
| `LLAMA_Z6_SCELTA_VELOCE` | 0 (off) | Fast candidate selection mode; mode 2 checks against `std::partial_sort` in tests. |
| `LLAMA_Z6_SOMMA_UNITA` | off | Combine expert rows into the shared-expert down operation; exact `1`. |
| `LLAMA_Z6_SPEC_CKPT_DEVICE` | 0 (off) | Keep target speculative checkpoints on device in the checkpoint path; positive. |
| `LLAMA_Z6_SQUADRA` | off | Use a dedicated CPU thread crew for generation experts; exact `1`, positive `LLAMA_Z6_ESPERTI_GEN`, and supported CPU instructions. |
| `LLAMA_Z6_TAPPE` | off | Enable stage timing; the server also records accepted-token stages when the variable is present. |
| `LLAMA_Z6_TESTA_PRIMA` | empty (off) | File containing token IDs whose output-head rows are computed early. |
| `LLAMA_Z6_TESTA_PRIMA_ALTRE` | 0 | Number of additional output-head rows computed by the helper. |
| `LLAMA_Z6_TESTO_CODA` | off | Reuse unchanged chat text and safe token prefixes; exact `1`. |
| `LLAMA_Z6_UN_GIRO` | off | Skip zero-slot expert matmuls and use one pass for cached/copied experts; exact `1`. |
| `LLAMA_Z6_VALORI_QUOTA` | 0.33,0.33 | Fractions of value rows computed early, `a` for expert layers and `b` for others; clamped to 0–0.9. |

The exact built-in `anticopia` strings are:

- `LLAMA_Z6_ANTICOPIA_MESSAGGIO`: `\n\nWait. All of this is already written above and is still valid. What have I not used yet? The last result says`
- `LLAMA_Z6_ANTICOPIA_NOTA`: `[This same call was made {n} times in a row and this was the result every time.]`
- `LLAMA_Z6_ANTICOPIA_CHIUSURA`: `\n\nI already worked through this in an earlier turn, so I stop repeating it and act on the latest results.\n`

## Build and test

From the repository root, with a CUDA compiler available:

```sh
cmake -B build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_CUDA_COMPILER=/path/to/nvcc
cmake --build build-cuda -j 16 --target llama-server test-anticopia test-chat
CUDA_VISIBLE_DEVICES="" ctest --test-dir build-cuda \
  -R 'test-anticopia|test-chat$' --output-on-failure
```

`build-cuda` is a build directory and is not part of the source changes.
With both options `OFF`, the UI asset script does not run npm and does not
download from Hugging Face. The server target still depends on
`llama-ui-assets`; in an existing build directory it can therefore reuse local
`dist` assets and emit a stale-asset warning. A clean directory without local
assets is the way to avoid reusing them, without enabling a download.

## Known limits

- The CPU expert paths require the instruction set and Linux/NUMA support checked
  in `llama-z6-moe-cpu.cpp`; otherwise they remain disabled or report unsupported.
- Several switches are intended only for the `nemochonk` architecture and its
  MoE cache. They can be ignored or rejected when those prerequisites are absent.
- Some variables are diagnostics or test modes, not production tuning knobs.
- Invalid `LLAMA_Z6_ANTICOPIA` values stop startup; other malformed values may
  disable a path or produce a warning, as implemented in the source.
- No performance claim is made here. Measurements must include the model files,
  GPU/CPU topology, context size, sampling parameters, and draft configuration.
