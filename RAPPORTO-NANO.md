# L101: lettura con esperti caldi

Ramo: `leva/lettura-caldi`.

Commit di implementazione:

- `69f2ce64c`: lancio parallelo degli esperti caldi in lettura.
- `996baad5e`: scambio adattivo, API del server, prova del percorso e documentazione.

## File

- Lancio: `src/llama-z6-peer.h`, `src/llama-z6-peer.cpp`, `src/llama-z6-moe-cpu.cpp`.
- Adattamento: `src/llama-z6-peer.h`, `src/llama-z6-peer.cpp`, `src/llama-z6-moe-cpu.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-ext.h`, `tools/server/server-context.cpp`.
- Prova e documentazione: `tests/test-z6-adatta.cpp`, `tests/CMakeLists.txt`, `docs/z6/README.md`.

## Implementazione

Il lancio usa `hot_prepare` prima della barriera, copia le righe di `x` durante la quantizzazione e avvia il grafo dopo la barriera. Se la preparazione fallisce, il calcolo CPU prende tutti gli esperti. Se il lancio fallisce dopo la barriera, il programma si ferma con un messaggio esplicito.

L'adattamento e attivo solo con `LLAMA_Z6_CALDI_ADATTA=1` e `LLAMA_Z6_CALDI_LETTURA=1`. Per ogni livello e per ogni istanza del peer mantiene i conteggi decaduti dei blocchi grandi. Lo scambio richiede almeno 12.288 token ancora da leggere e almeno 2 blocchi contati. Dopo 16 blocchi si ricontrolla; un nuovo scambio richiede un aumento della quota stimata di almeno 0,10.

La conversione usa `llama_z6_hot_up` e `llama_z6_hot_down`, in parallelo con il crew quando disponibile o con thread propri. Usa una memoria registrata riutilizzata di 64 MiB per dispositivo helper, upload asincrono e sincronizzazione di owner e helper. Gli esperti con esponente minore di 2 restano sul CPU. `copy`, `slots`, `slot_of` e la mappa del cache sono aggiornati in place; gli indirizzi dei tensori non cambiano. Prima del primo graph piccolo il peer ripristina la lista originale.

## Build

Comando eseguito con exit 0:

```sh
nice -n 19 taskset -c 60-79 cmake --build build-leve -j 18 --target llama-server test-z6-adatta test-z6-caldi test-z6-hot-graph test-z6-lettura test-moe-cache-ops test-backend-ops
```

## Prova del percorso completo

La prova usa 32 esperti finti, matrici MXFP4 reali di forma 768 x 4096, quattro thread CPU e due backends CUDA distinti. Il confronto e bit per bit contro `llama_z6_moe_cpu_compute` senza peer. Ogni esecuzione sotto usa `timeout 300`.

Senza variabili:

```sh
CUDA_VISIBLE_DEVICES=0,1 timeout 300 build-leve/bin/test-z6-adatta basic
```

Esito: exit 0; sei richiami con token, coppie ed esperti diversi, tutti `OK`.

Con lettura:

```sh
CUDA_VISIBLE_DEVICES=0,1 LLAMA_Z6_DENSE_DIVISE=16 LLAMA_Z6_CALDI_LETTURA=1 timeout 300 build-leve/bin/test-z6-adatta basic
```

Esito: exit 0; sei richiami, tutti `OK` e identici al bit al riferimento CPU.

Con `ADATTA` senza `CALDI_LETTURA`:

```sh
CUDA_VISIBLE_DEVICES=0,1 LLAMA_Z6_DENSE_DIVISE=16 LLAMA_Z6_CALDI_ADATTA=1 timeout 300 build-leve/bin/test-z6-adatta basic
```

Esito: exit 0; il fallback CPU produce gli stessi risultati.

Scambio, ricontrollo e ritorno:

```sh
CUDA_VISIBLE_DEVICES=0,1 LLAMA_Z6_DENSE_DIVISE=16 LLAMA_Z6_CALDI_LETTURA=1 LLAMA_Z6_CALDI_ADATTA=1 timeout 300 build-leve/bin/test-z6-adatta adapt
```

Esito: exit 0. Sono passati i sei richiami iniziali, il caso senza esperti caldi usati, lo scambio, il ricontrollo dopo 16 blocchi, il controllo che 12.287 token non fanno scambiare e che 12.288 ne permettono lo scambio, il ritorno alla mappa originale e la chiamata piccola dopo il ritorno. Tutti i confronti sono `OK`.

Log misurati in questa esecuzione:

```text
layer 0: 4 experts changed, 12.75 MiB, 31.66 ms, quota 0.059 -> 0.049
layer 0: 4 experts changed, 12.75 MiB, 32.06 ms, quota 0.000 -> 1.000
layer 0: restored 4 experts, 12.75 MiB, 30.80 ms, quota 1.000 -> 0.000
```

Casi rimanenti:

```sh
CUDA_VISIBLE_DEVICES=0,1 LLAMA_Z6_DENSE_DIVISE=16 LLAMA_Z6_CALDI_LETTURA=1 timeout 300 build-leve/bin/test-z6-adatta allhot
CUDA_VISIBLE_DEVICES=0,1 LLAMA_Z6_DENSE_DIVISE=16 LLAMA_Z6_CALDI_LETTURA=1 timeout 300 build-leve/bin/test-z6-adatta none
```

Entrambi exit 0: tutti gli esperti caldi e livello senza esperti caldi, risultati identici al bit.

## Test preesistenti

- `CUDA_VISIBLE_DEVICES=1 timeout 300 build-leve/bin/test-z6-caldi`: exit 0, `14 runs, 0 failures`.
- `CUDA_VISIBLE_DEVICES=1 timeout 300 build-leve/bin/test-z6-hot-graph 32`: exit 0, `shared hot graph: tokens=32 OK, nonzero=3072`.
- `CUDA_VISIBLE_DEVICES=1 timeout 300 build-leve/bin/test-z6-lettura --quick`: exit 0, `2 runs, 0 failures`.
- `CUDA_VISIBLE_DEVICES=1 timeout 300 build-leve/bin/test-moe-cache-ops`: exit 0, `25 passed, 0 failed`; il test riporta anche `24 of 24 not supported` sul CPU.
- `CUDA_VISIBLE_DEVICES=1 timeout 300 build-leve/bin/test-backend-ops`: exit 124 per scadenza di `timeout 300`; non e stato letto un riepilogo finale e non e dichiarato passato.

## Tempi e limiti

Il modello vero non e stato caricato e il server non e stato avviato. Quindi non ho misurato il scambio reale di circa 7 GB su due schede e non posso confermare l'obiettivo di 1,5 s. I 31-32 ms sopra riguardano solo lo scambio sintetico di 12,75 MiB con due RTX 3060; non sono una extrapolazione valida per 7 GB.

La prova usa `llama_z6_peer::init_hot_reading`, non il factory completo con modello e cache reale. La chiamata piccola dopo il ritorno e una chiamata di `llama_z6_moe_cpu_compute` con un token; non e il grafo CUDA completo del blocco piccolo di scrittura. Il percorso `z6_update_rows` con cache reale non e stato verificato dalla prova, perche il peer di test non ha cache.

Nel primo scambio sintetico la quota misurata scende da 0,059 a 0,049 perche l'esperto con esponente non caricabile viene saltato dopo la scelta dei candidati. I risultati restano identici al bit, ma questo e un limite da conoscere prima di usare l'adattamento sul modello vero.
