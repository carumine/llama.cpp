#include "anticopia.h"

#include "chat.h"
#include "log.h"
#include "unicode.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

static uint64_t mescola(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h *= 0xff51afd7ed558ccdull;
    return h ^ (h >> 32);
}

template <typename T>
static uint64_t impronta(const T * v, size_t n) {
    uint64_t h = 0x243f6a8885a308d3ull;
    for (size_t i = 0; i < n; i++) {
        h = mescola(h, (uint64_t) v[i]);
    }
    return h;
}

//
// parametri
//

static double leggi_env(const char * nome, double predefinito, double minimo, double massimo, bool intero) {
    const char * s = getenv(nome);
    if (!s || !*s) {
        return predefinito;
    }
    char * fine = nullptr;
    const double v = strtod(s, &fine);
    if (*fine || !(v >= minimo && v <= massimo) || (intero && v != (int) v)) {
        throw std::invalid_argument(std::string(nome) + ": valore non valido «" + s + "»");
    }
    return v;
}

const common_anticopia_params & common_anticopia_get_params() {
    static const common_anticopia_params params = [] {
        common_anticopia_params p;
        p.modo       = (int)   leggi_env("LLAMA_Z6_ANTICOPIA",            p.modo,       0,   COMMON_ANTICOPIA_MODO_MAX, true);
        p.finestra   = (int)   leggi_env("LLAMA_Z6_ANTICOPIA_FINESTRA",   p.finestra,   32,  8192, true);
        p.soglia     = (float) leggi_env("LLAMA_Z6_ANTICOPIA_SOGLIA",     p.soglia,     0.1, 1.0,  false);
        p.deviazioni = (int)   leggi_env("LLAMA_Z6_ANTICOPIA_DEVIAZIONI", p.deviazioni, 1,   1000, true);
        p.quota      = (float) leggi_env("LLAMA_Z6_ANTICOPIA_QUOTA",      p.quota,      0.0, 1.0,  false);
        p.min_resto  = (int)   leggi_env("LLAMA_Z6_ANTICOPIA_RESTO",      p.min_resto,  0,   1000, true);
        p.ripetute   = (int)   leggi_env("LLAMA_Z6_ANTICOPIA_RIPETUTE",   p.ripetute,   1,   1000, true);
        p.riga       = (int)   leggi_env("LLAMA_Z6_ANTICOPIA_RIGA",      p.riga,       0,   1000, true);
        if (const char * m = getenv("LLAMA_Z6_ANTICOPIA_MESSAGGIO"); m && *m) {
            p.messaggio = m;
        }
        if (const char * m = getenv("LLAMA_Z6_ANTICOPIA_NOTA"); m && *m) {
            p.nota = m;
        }
        if (const char * m = getenv("LLAMA_Z6_ANTICOPIA_CHIUSURA"); m && *m) {
            p.chiusura = m;
        }
        if (p.modo & ~COMMON_ANTICOPIA_MODO_MAX) {
            throw std::invalid_argument("LLAMA_Z6_ANTICOPIA: valore non valido, si sommano 1, 4, 8 e 16");
        }
        if (p.modo) {
            LOG_INF("anticopia: LLAMA_Z6_ANTICOPIA=%d (chiude %d, devia %d, sfronda %d, comprime %d), finestra %d token, soglia %.2f, deviazioni %d, quota %.2f, min_resto %d, ripetute %d, riga %d\n",
                    p.modo, p.modo & 1, p.devia(), p.sfronda(), p.comprime(), p.finestra, p.soglia, p.deviazioni, p.quota, p.min_resto, p.ripetute, p.riga);
        }
        return p;
    }();
    return params;
}

common_anticopia_params common_anticopia_get_params(int modo, const std::string & messaggio) {
    common_anticopia_params p = common_anticopia_get_params();
    if (modo >= 0) {
        p.modo = modo;
    }
    if (!messaggio.empty()) {
        p.messaggio = messaggio;
    }
    return p;
}

//
// guardia
//

common_anticopia::common_anticopia(
        const llama_vocab               * vocab,
        const common_anticopia_params   & params,
        const llama_tokens              & inizio,
        const std::vector<llama_tokens> & fini,
        const llama_tokens              & messaggio,
        const llama_tokens              & fine_riga,
        const llama_tokens              & fence) :
        vocab(vocab), soglia(params.soglia), deviazioni(params.devia() ? params.deviazioni : 0), inizio(inizio), messaggio(messaggio),
        riga(params.riga), n_coda(std::max(GRAMMO, inizio.size())), finestra(params.finestra, 0) {
    this->fine_riga = fine_riga;
    this->fence     = fence;
    if (riga > 0 && vocab != nullptr) {
        // i token fatti a mano hanno la precedenza; altrimenti li ricava dal vocabolario
        if (this->fine_riga.empty()) {
            this->fine_riga = common_tokenize(vocab, "\n", false, true);
        }
        if (this->fence.empty()) {
            this->fence = common_tokenize(vocab, "```", false, true);
        }
    }
    n_coda = std::max({ n_coda, this->fine_riga.size(), this->fence.size() });
    for (const auto & f : fini) {
        if (!f.empty()) {
            this->fini.push_back(f);
            n_coda = std::max(n_coda, f.size());
        }
    }
    azzera();
}

void common_anticopia::azzera() {
    noti   = std::make_shared<std::unordered_set<uint64_t>>();
    dentro = false;
    genera = false;
    blocco_aperto = false;
    coda.clear();
    blocco.clear();
    apri();
}

void common_anticopia::apri() {
    n                = 0;
    n_deviazioni     = 0;
    attesa           = false;
    n_attesa         = 0;
    forzati.clear();
    pos_forzati      = 0;
    chiusura_chiesta = false;
    svuota_finestra();
}

// la deviazione è decisa: prepara la sequenza da forzare. Se il blocco di codice è aperto lo chiude prima, terminando la
// riga se non è già finita; poi viene la frase.
void common_anticopia::avvia_frase() {
    svuota_finestra();
    forzati.clear();
    if (blocco_aperto && !fence.empty()) {
        if (!a_capo) {
            forzati.insert(forzati.end(), fine_riga.begin(), fine_riga.end());
        }
        forzati.insert(forzati.end(), fence.begin(), fence.end());
    }
    forzati.insert(forzati.end(), messaggio.begin(), messaggio.end());
    pos_forzati = 0;
}

void common_anticopia::svuota_finestra() {
    n_utili   = 0;
    n_coperti = 0;
    std::fill(finestra.begin(), finestra.end(), 0);
}

bool common_anticopia::finisce_con(const llama_tokens & seq) const {
    return !seq.empty() && coda.size() >= seq.size() && std::equal(seq.begin(), seq.end(), coda.end() - seq.size());
}

void common_anticopia::accetta_prompt(llama_token token) {
    coda.push_back(token);
    if (coda.size() > n_coda) {
        coda.erase(coda.begin());
    }

    if (!dentro) {
        if (finisce_con(inizio)) {
            dentro = true;
            blocco.clear();
            blocco_aperto = false;
            a_capo        = false;
            apici         = 0;
        }
        return;
    }

    blocco.push_back(token);
    for (const auto & f : fini) {
        if (finisce_con(f)) {
            const size_t n_testo = blocco.size() - std::min(blocco.size(), f.size());
            for (size_t i = GRAMMO; i <= n_testo; i++) {
                noti->insert(impronta(blocco.data() + i - GRAMMO, GRAMMO));
            }
            blocco.clear();
            dentro = false;
            return;
        }
    }
}

// a capo e ``` si cercano nel testo: nel vocabolario stanno spesso attaccati ad altro («;\n», «{\n», «```\n»)
void common_anticopia::segui_riga(llama_token token) {
    if (riga <= 0) {
        return;
    }
    if (vocab == nullptr) { // token fatti a mano
        a_capo = finisce_con(fine_riga);
        if (!fence.empty() && finisce_con(fence)) {
            blocco_aperto = !blocco_aperto;
        }
        return;
    }
    const std::string pezzo = common_token_to_piece(vocab, token, true);
    for (const char c : pezzo) {
        apici = c == '`' ? apici + 1 : 0;
        if (apici == 3) {
            blocco_aperto = !blocco_aperto;
        }
    }
    if (const size_t p = pezzo.rfind('\n'); p != std::string::npos) {
        a_capo = pezzo.find_first_not_of(" \t", p + 1) == std::string::npos;
    } else {
        a_capo = a_capo && pezzo.find_first_not_of(" \t") == std::string::npos; // l'inizio della riga, solo spazi
    }
}

common_anticopia::esito common_anticopia::accetta_generato(llama_token token) {
    if (!genera) {
        // il prompt può finire con il ragionamento già aperto: quello in corso comincia qui
        genera = true;
        blocco.clear();
        apri();
    }

    coda.push_back(token);
    if (coda.size() > n_coda) {
        coda.erase(coda.begin());
    }

    if (!dentro) {
        if (finisce_con(inizio)) {
            dentro = true;
            apri();
            blocco_aperto = false;
            a_capo        = false;
            apici         = 0;
        }
        return NIENTE;
    }

    for (const auto & f : fini) {
        if (finisce_con(f)) {
            dentro = false;
            attesa = false;
            forzati.clear();
            pos_forzati = 0;
            return NIENTE;
        }
    }

    segui_riga(token);

    n++;

    if (attesa) {
        // la frase aspetta la fine della riga, al massimo `riga` token: intanto il testo continua senza essere misurato
        n_attesa++;
        if (a_capo || n_attesa >= riga) {
            attesa = false;
            n_deviazioni++;
            avvia_frase();
            return DEVIA;
        }
        return NIENTE;
    }

    if (pos_forzati < forzati.size()) {
        // la sequenza forzata non conta come copia; un token diverso da quello forzato vuol dire che qualcun altro comanda: si lascia perdere
        pos_forzati = token == forzati[pos_forzati] ? pos_forzati + 1 : forzati.size();
        return NIENTE;
    }

    const size_t w = finestra.size();

    n_coperti -= finestra[n_utili % w];
    finestra[n_utili % w] = 0;
    n_utili++;

    if (n_utili >= GRAMMO && noti->count(impronta(coda.data() + coda.size() - GRAMMO, GRAMMO))) {
        for (size_t i = 0; i < GRAMMO; i++) {
            uint8_t & c = finestra[(n_utili - 1 - i) % w];
            n_coperti += 1 - c;
            c = 1;
        }
    }

    if (chiusura_chiesta || n_utili < w || n_coperti < soglia * w) {
        return NIENTE;
    }
    if (vocab != nullptr && !common_utf8_is_complete(common_token_to_piece(vocab, token, false))) {
        return NIENTE;
    }
    if (n_deviazioni < deviazioni && !messaggio.empty()) {
        if (riga > 0 && !fine_riga.empty()) {
            attesa   = true; // la frase aspetta la fine della riga, al massimo `riga` token
            n_attesa = 0;
            return NIENTE;
        }
        n_deviazioni++;
        forzati = messaggio;
        pos_forzati = 0;
        svuota_finestra();
        return DEVIA;
    }
    return CHIUDI;
}

void common_anticopia::applica(llama_token_data_array * cur_p) const {
    if (pos_forzati >= forzati.size()) {
        return;
    }
    for (size_t i = 0; i < cur_p->size; i++) {
        if (cur_p->data[i].id != forzati[pos_forzati]) {
            cur_p->data[i].logit = -INFINITY;
        }
    }
}

//
// storia
//

static constexpr size_t GRAMMO_PAROLE = 12; // parole uguali di fila che contano come copia

struct parola {
    size_t   da;
    size_t   a;
    uint64_t impronta;
};

static std::vector<parola> dividi(const std::string & testo) {
    std::vector<parola> r;
    for (size_t p = 0; p < testo.size();) {
        while (p < testo.size() && isspace((unsigned char) testo[p])) {
            p++;
        }
        const size_t da = p;
        while (p < testo.size() && !isspace((unsigned char) testo[p])) {
            p++;
        }
        if (p > da) {
            r.push_back({ da, p, std::hash<std::string_view>{}(std::string_view(testo).substr(da, p - da)) });
        }
    }
    return r;
}

// per ogni parola: sta in una sequenza di GRAMMO_PAROLE già nota? In `grammi` le impronte di tutte le sequenze del testo
static std::vector<bool> ricopiate(const std::vector<parola> & parole, const std::unordered_set<uint64_t> & noti, std::vector<uint64_t> & grammi) {
    std::vector<uint64_t> v(parole.size());
    for (size_t i = 0; i < parole.size(); i++) {
        v[i] = parole[i].impronta;
    }
    std::vector<bool> r(parole.size(), false);
    for (size_t j = 0; j + GRAMMO_PAROLE <= v.size(); j++) {
        grammi.push_back(impronta(v.data() + j, GRAMMO_PAROLE));
        if (noti.count(grammi.back())) {
            std::fill(r.begin() + j, r.begin() + j + GRAMMO_PAROLE, true);
        }
    }
    return r;
}

static bool ha_ragionamento(const common_chat_msg & m) {
    return m.role == "assistant" && !m.reasoning_content.empty();
}

size_t common_anticopia_sfronda(std::vector<common_chat_msg> & msgs, float quota, int min_resto) {
    static constexpr size_t MIN_PEZZO = 24; // parole: pezzi ricopiati più corti restano
    static constexpr size_t MAX_BUCO  = 8;  // parole diverse fra due pezzi ricopiati che si tolgono insieme ai pezzi (i ritocchi)
    static const std::string SEGNO = "[...]";

    std::unordered_set<uint64_t> noti;
    size_t n_accorciati = 0;

    for (auto & m : msgs) {
        if (!ha_ragionamento(m)) {
            continue;
        }
        const auto parole = dividi(m.reasoning_content);
        std::vector<uint64_t> grammi;
        const auto r = ricopiate(parole, noti, grammi);
        // Il testo intero conta come già visto anche se il messaggio sarà poi svuotato.
        noti.insert(grammi.begin(), grammi.end());

        std::string testo;
        size_t scritto = 0; // byte già passati in `testo`
        size_t tolte   = 0; // parole
        for (size_t i = 0; i < parole.size();) {
            if (!r[i]) {
                i++;
                continue;
            }
            size_t fine = i; // una dopo l'ultima ricopiata del pezzo
            for (size_t j = i; j < parole.size() && j - fine <= MAX_BUCO; j++) {
                if (r[j]) {
                    fine = j + 1;
                }
            }
            if (fine - i >= MIN_PEZZO) {
                testo.append(m.reasoning_content, scritto, parole[i].da - scritto);
                testo += SEGNO;
                scritto = parole[fine - 1].a;
                tolte  += fine - i;
            }
            i = fine;
        }
        if (scritto && tolte >= quota * parole.size()) {
            const size_t rimanenti = parole.size() - tolte;
            if (min_resto > 0 && rimanenti < (size_t) min_resto) {
                m.reasoning_content.clear();
            } else {
                testo.append(m.reasoning_content, scritto, std::string::npos);
                m.reasoning_content = std::move(testo);
            }
            n_accorciati++;
        }
    }
    return n_accorciati;
}

// l'azione di un messaggio (nomi e argomenti delle chiamate) e il suo esito, i messaggi fino a `fine`; vuota se non è un'azione con un esito
static std::string azione_ed_esito(const std::vector<common_chat_msg> & msgs, size_t i, size_t fine) {
    std::string res;
    if (msgs[i].role != "assistant" || msgs[i].tool_calls.empty() || fine == i + 1) {
        return res;
    }
    auto aggiungi = [&](const std::string & s) {
        res += std::to_string(s.size()) + ":" + s;
    };
    for (const auto & c : msgs[i].tool_calls) {
        aggiungi(c.name);
        aggiungi(c.arguments);
    }
    for (size_t j = i + 1; j < fine; j++) {
        aggiungi(msgs[j].render_content());
    }
    return res;
}

size_t common_anticopia_comprimi(std::vector<common_chat_msg> & msgs, size_t massimo, const std::string & nota) {
    std::vector<common_chat_msg> resto;
    std::string prima;
    size_t n       = 0; // volte di fila
    size_t n_tolti = 0;

    // la nota va nell'ultimo esito rimasto, che è l'ultimo messaggio di `resto`
    auto chiudi_serie = [&] {
        if (n <= massimo || prima.empty()) {
            return;
        }
        std::string frase = nota;
        for (size_t p = 0; (p = frase.find("{n}", p)) != std::string::npos;) {
            frase.replace(p, 3, std::to_string(n));
        }
        auto & m = resto.back();
        if (m.content_parts.empty()) {
            m.content += "\n\n" + frase;
        } else {
            common_chat_msg_content_part parte;
            parte.type = "text";
            parte.text = frase;
            m.content_parts.push_back(std::move(parte));
        }
    };

    for (size_t i = 0; i < msgs.size();) {
        size_t fine = i + 1;
        if (msgs[i].role == "assistant" && !msgs[i].tool_calls.empty()) {
            while (fine < msgs.size() && msgs[fine].role == "tool") {
                fine++;
            }
        }
        std::string questa = azione_ed_esito(msgs, i, fine);
        if (!questa.empty() && questa == prima) {
            n++;
        } else {
            chiudi_serie();
            prima = std::move(questa);
            n     = 1;
        }
        if (n > massimo) {
            n_tolti++;
        } else {
            resto.insert(resto.end(), msgs.begin() + i, msgs.begin() + fine);
        }
        i = fine;
    }
    chiudi_serie();
    if (n_tolti > 0) {
        msgs = std::move(resto);
    }
    return n_tolti;
}
