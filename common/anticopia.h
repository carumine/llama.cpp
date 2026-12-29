#pragma once

#include "common.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

struct common_chat_msg;

// Z6 (LLAMA_Z6_ANTICOPIA, spenta di default). Con il ragionamento dei turni passati nel prompt un modello può mettersi a
// ricopiarlo alla lettera a ogni turno: ogni copia entra nel prompt, rinforza la successiva e i risultati nuovi non vengono letti.
// Si sommano:
//   1 = chiude: chiude il ragionamento in corso quando ricopia quelli già nel prompt
//   4 = devia:  interrompe la copia con una frase e lascia continuare il ragionamento; dopo `deviazioni` volte lo chiude
//   8 = sfronda: toglie dai ragionamenti passati i pezzi già scritti in uno precedente, la prima volta resta
//  16 = comprime: di una stessa azione con lo stesso esito più volte di fila (un comando negato, ripetuto a ogni turno) la storia
//       tiene le prime `ripetute`, e l'ultimo esito dice quante sono state. Sono turni brevi, che la guardia non vede: il modello
//       continua la serie che legge, e una frase all'inizio del ragionamento non basta a fermarlo
// Senza ragionamenti ricopiati il prompt e i token generati restano identici.
// Misurato su Mistral 5 Nano: la cura è sfronda (la storia senza doppioni non si ricopia più), la guardia è una rete di
// sicurezza. La finestra è larga apposta: molti turni cominciano riscrivendo i requisiti, 300-550 token, e il ragionamento
// nuovo viene dopo; una finestra di 128 o 256 lo taglierebbe.
struct common_anticopia_params {
    int   modo       = 0;    // LLAMA_Z6_ANTICOPIA, o il campo «anticopia» della richiesta
    int   finestra   = 512;  // LLAMA_Z6_ANTICOPIA_FINESTRA: ultimi token del ragionamento in corso su cui si misura la copia
    float soglia     = 0.9f; // LLAMA_Z6_ANTICOPIA_SOGLIA: quota ricopiata della finestra che fa scattare la guardia
    int   deviazioni = 1;    // LLAMA_Z6_ANTICOPIA_DEVIAZIONI: quante volte si devia prima di chiudere
    float quota      = 0.0f; // LLAMA_Z6_ANTICOPIA_QUOTA: sfronda solo i ragionamenti ricopiati almeno per questa parte, vedi sotto
    int   min_resto  = 0;    // LLAMA_Z6_ANTICOPIA_RESTO: parole rimaste minime prima di svuotare un ragionamento accorciato
    std::string messaggio =  // LLAMA_Z6_ANTICOPIA_MESSAGGIO: la frase della deviazione, dentro il ragionamento
        "\n\nWait. All of this is already written above and is still valid. What have I not used yet? The last result says";
    int   ripetute   = 2;    // LLAMA_Z6_ANTICOPIA_RIPETUTE: volte di fila che restano nella storia
    std::string nota =       // LLAMA_Z6_ANTICOPIA_NOTA: la riga in più nell'ultimo esito rimasto, {n} = quante volte di fila
        "[This same call was made {n} times in a row and this was the result every time.]";
    std::string chiusura =   // LLAMA_Z6_ANTICOPIA_CHIUSURA: la frase prima di chiudere, se la richiesta non ha già la sua
        "\n\nI already worked through this in an earlier turn, so I stop repeating it and act on the latest results.\n";

    bool guardia() const { return modo & (1 | 4); }
    bool devia()   const { return modo & 4; }
    bool sfronda() const { return modo & 8; }
    bool comprime() const { return modo & 16; }
};

constexpr int COMMON_ANTICOPIA_MODO_MAX = 1 | 4 | 8 | 16;

// letti dall'ambiente una volta sola; un valore non valido ferma il programma, non cambia il comportamento in silenzio
const common_anticopia_params & common_anticopia_get_params();

// quelli dell'ambiente con il modo e la frase chiesti dalla richiesta, se ci sono (-1 e vuota = non ci sono)
common_anticopia_params common_anticopia_get_params(int modo, const std::string & messaggio = "");

// La guardia. Vede tutti i token del prompt e poi quelli generati. Copiarla costa poco: l'indice dei ragionamenti passati è
// condiviso e non cambia più dopo il prompt (il server salva e ripristina il campionatore a ogni passo con le bozze).
struct common_anticopia {
    enum esito { NIENTE, DEVIA, CHIUDI };

    common_anticopia(
            const llama_vocab               * vocab,  // solo per non tagliare un carattere UTF-8 a metà; può essere nullptr
            const common_anticopia_params   & params,
            const llama_tokens              & inizio, // sequenza che apre il ragionamento
            const std::vector<llama_tokens> & fini,   // sequenze che lo chiudono
            const llama_tokens              & messaggio);

    void azzera();

    void accetta_prompt(llama_token token);

    // DEVIA: da qui applica() forza la frase, poi il ragionamento continua. CHIUDI: tocca a chi chiama, e resta finché non si
    // chiama chiusa()
    esito accetta_generato(llama_token token);

    void chiusa() { chiusura_chiesta = true; }

    // mentre si devia lascia possibile solo il prossimo token della frase
    void applica(llama_token_data_array * cur_p) const;

    bool devia_ora() const { return pos_messaggio < messaggio.size(); } // applica() cambia i candidati

    size_t n_blocco()  const { return n; }           // token del ragionamento in corso
    float  copertura() const { return finestra.empty() ? 0.0f : (float) n_coperti / finestra.size(); }

private:
    static constexpr size_t GRAMMO = 16; // token uguali di fila che contano come copia

    bool finisce_con(const llama_tokens & seq) const;
    void apri();
    void svuota_finestra();

    const llama_vocab *       vocab;
    float                     soglia;
    int                       deviazioni;
    llama_tokens              inizio;
    std::vector<llama_tokens> fini;
    llama_tokens              messaggio;
    size_t                    n_coda; // token da ricordare per riconoscere tag e grammi

    std::shared_ptr<std::unordered_set<uint64_t>> noti; // impronte dei grammi nei ragionamenti passati

    bool         dentro           = false;
    bool         genera           = false;
    bool         chiusura_chiesta = false;
    llama_tokens coda;   // ultimi token visti
    llama_tokens blocco; // ragionamento del prompt che si sta leggendo

    int                  n_deviazioni = 0; // fatte nel ragionamento in corso
    size_t               pos_messaggio = 0; // prossimo token della frase; messaggio.size() = non si sta deviando
    size_t               n         = 0; // token generati nel ragionamento in corso
    size_t               n_utili   = 0; // di questi, quelli dall'ultima deviazione
    size_t               n_coperti = 0;
    std::vector<uint8_t> finestra;      // per ognuno degli ultimi token: ricopiato o no
};

// Il filtro sulla storia. La decisione su un messaggio dipende solo da quelli prima: allungando la conversazione il prefisso del
// prompt non cambia. Un ragionamento accorciato va però riletto dal server al posto di quello appena generato: con `quota` > 0 si
// accorciano solo quelli in cui i pezzi da togliere sono almeno quella parte delle parole.
// Un ragionamento accorciato a cui restano meno di `min_resto` parole si svuota: un «[...]» da solo non dice niente al modello.
// Ritorna quanti ne ha accorciati.
size_t common_anticopia_sfronda(std::vector<common_chat_msg> & msgs, float quota = 0.0f, int min_resto = 0);

// Il filtro sulle azioni ripetute (16): toglie le coppie azione ed esito oltre la massimo-esima di fila. Un messaggio di altri in
// mezzo, per esempio «riprova» dell'utente, interrompe la serie. Anche qui il prefisso resta, tranne la nota quando la serie si
// allunga. Ritorna quante coppie ha tolto
size_t common_anticopia_comprimi(std::vector<common_chat_msg> & msgs, size_t massimo, const std::string & nota);
