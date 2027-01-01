// Z6 (LLAMA_Z6_ANTICOPIA): guardia contro il ragionamento ricopiato e filtro sulla storia

#include "anticopia.h"
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "reasoning-budget.h"
#include "sampling.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static const llama_token APRE   = 1;
static const llama_token CHIUDE = 2;
static const llama_token NL     = 8001; // fine della riga
static const llama_token FENCE  = 8002; // apre/chiude un blocco di codice (```)

static llama_tokens testo(size_t n, uint32_t seme) {
    std::mt19937 rng(seme);
    llama_tokens r(n);
    for (auto & t : r) {
        t = 10 + rng() % 5000;
    }
    return r;
}

static common_anticopia_params parametri(int modo = 1) {
    common_anticopia_params p;
    p.modo       = modo;
    p.finestra   = 256;
    p.deviazioni = 2;
    return p;
}

static const llama_tokens FRASE = { 7001, 7002, 7003, 7004, 7005 };

static common_anticopia guardia(const std::vector<llama_tokens> & passati, bool prompt_aperto = false, const llama_tokens & fuori = {}, int modo = 1) {
    common_anticopia g(nullptr, parametri(modo), { APRE }, { { CHIUDE } }, FRASE);
    for (const auto & p : passati) {
        g.accetta_prompt(APRE);
        for (auto t : p) {
            g.accetta_prompt(t);
        }
        g.accetta_prompt(CHIUDE);
        g.accetta_prompt(7);
    }
    for (auto t : fuori) {
        g.accetta_prompt(t);
    }
    if (prompt_aperto) {
        g.accetta_prompt(APRE);
    }
    return g;
}

// come guardia(), ma con la feature riga: NL finisce la riga, FENCE apre/chiude un blocco di codice
static common_anticopia guardia_r(const std::vector<llama_tokens> & passati, int riga, bool prompt_aperto = false) {
    common_anticopia_params p = parametri(4);
    p.riga       = riga;
    p.deviazioni = 1;
    common_anticopia g(nullptr, p, { APRE }, { { CHIUDE } }, FRASE, { NL }, { FENCE });
    for (const auto & passato : passati) {
        g.accetta_prompt(APRE);
        for (auto t : passato) {
            g.accetta_prompt(t);
        }
        g.accetta_prompt(CHIUDE);
        g.accetta_prompt(7);
    }
    if (prompt_aperto) {
        g.accetta_prompt(APRE);
    }
    return g;
}

// token del ragionamento dopo i quali la guardia chiede la chiusura, 0 = mai
static size_t chiude_a(common_anticopia & g, const llama_tokens & t, bool con_tag = true) {
    if (con_tag) {
        assert(!g.accetta_generato(APRE));
    }
    for (size_t i = 0; i < t.size(); i++) {
        const auto esito = g.accetta_generato(t[i]);
        assert(esito != common_anticopia::DEVIA);
        if (esito == common_anticopia::CHIUDI) {
            g.chiusa();
            for (size_t j = i + 1; j < t.size(); j++) {
                assert(!g.accetta_generato(t[j])); // una volta sola per ragionamento
            }
            return i + 1;
        }
    }
    return 0;
}

static llama_tokens cambia_ogni(llama_tokens t, size_t passo) {
    for (size_t i = passo - 1; i < t.size(); i += passo) {
        t[i] = 9000 + i % 100;
    }
    return t;
}

static void prova_guardia() {
    const auto a = testo(3000, 1);
    const auto b = testo(3000, 2);
    const size_t w = parametri().finestra;

    { auto g = guardia({ a });       assert(chiude_a(g, a) == w); }        // copia dal primo token
    { auto g = guardia({ b, a });    assert(chiude_a(g, a) == w); }        // da uno qualsiasi dei passati
    { auto g = guardia({ a }, true); assert(chiude_a(g, a, false) == w); } // prompt che finisce con il ragionamento aperto
    { auto g = guardia({ a });       assert(chiude_a(g, b) == 0); }        // testo nuovo
    { auto g = guardia({});          assert(chiude_a(g, a) == 0); }        // nessun passato
    { auto g = guardia({ b }, false, a); assert(chiude_a(g, a) == 0); }    // copia di un file o di un risultato: non è ragionamento
    { auto g = guardia({ a });       assert(chiude_a(g, cambia_ogni(a, 40)) == w); } // copia con ritocchi
    { auto g = guardia({ a });       assert(chiude_a(g, cambia_ogni(a, 12)) == 0); } // troppo diversa: nessuna sequenza di 16

    { // testo nuovo, poi copia: scatta quando la copia riempie la finestra per la soglia
        auto g = guardia({ a });
        auto t = testo(500, 3);
        t.insert(t.end(), a.begin() + 1000, a.begin() + 2000);
        const size_t n = chiude_a(g, t);
        assert(n >= 500 + (size_t) (0.9 * w) && n <= 500 + w);
    }
    { // una citazione breve non basta
        auto g = guardia({ a });
        auto t = testo(500, 3);
        t.insert(t.end(), a.begin(), a.begin() + 200);
        const auto c = testo(500, 4);
        t.insert(t.end(), c.begin(), c.end());
        assert(chiude_a(g, t) == 0);
    }
    { // fuori dal ragionamento (chiamate agli strumenti, file riscritti) si può ricopiare
        auto g = guardia({ a });
        assert(!g.accetta_generato(APRE));
        assert(!g.accetta_generato(50));
        assert(!g.accetta_generato(CHIUDE));
        assert(chiude_a(g, a, false) == 0);
        assert(chiude_a(g, a) == w); // un secondo ragionamento nella stessa risposta riparte da zero
    }
    { // salvataggio e ripristino a metà (bozze): la copia della guardia arriva alla stessa decisione
        auto g = guardia({ a });
        g.accetta_generato(APRE);
        for (size_t i = 0; i < 200; i++) {
            assert(!g.accetta_generato(a[i]));
        }
        common_anticopia salvata = g;
        for (size_t i = 0; i < 40; i++) {
            assert(!g.accetta_generato(b[i])); // bozza sbagliata
        }
        g = salvata;
        size_t n = 200;
        while (!g.accetta_generato(a[n])) {
            n++;
        }
        assert(n + 1 == w);
    }
    { // azzera() dimentica il prompt
        auto g = guardia({ a });
        g.azzera();
        assert(chiude_a(g, a) == 0);
    }
    printf("guardia: ok\n");
}

// il token che applica() lascia possibile, -1 se li lascia tutti
static llama_token forzato(const common_anticopia & g) {
    std::vector<llama_token_data> d;
    for (llama_token t = 0; t < 10000; t++) {
        d.push_back({ t, 1.0f, 0.0f });
    }
    llama_token_data_array a = { d.data(), d.size(), -1, false };
    g.applica(&a);
    llama_token r = -1;
    size_t n_possibili = 0;
    for (const auto & x : d) {
        if (x.logit != -INFINITY) {
            n_possibili++;
            r = x.id;
        }
    }
    assert(n_possibili == 1 || n_possibili == d.size());
    return n_possibili == 1 ? r : -1;
}

static void prova_deviazione() {
    const auto a = testo(3000, 1);
    const auto b = testo(3000, 2);
    const size_t w = parametri().finestra;

    auto g = guardia({ a }, false, {}, 4);
    size_t p = 0;
    auto copia = [&]() { // copia da `a` finché la guardia non dice qualcosa
        for (size_t i = 0; ; i++) {
            assert(i < w);
            assert(forzato(g) == -1);
            const auto e = g.accetta_generato(a[p++]);
            if (e != common_anticopia::NIENTE) {
                assert(i + 1 == w);
                return e;
            }
        }
    };
    auto segui = [&]() { // la frase, un token alla volta; una bozza sbagliata nel mezzo si annulla con la copia salvata
        for (size_t i = 0; i < FRASE.size(); i++) {
            assert(forzato(g) == FRASE[i]);
            common_anticopia salvata = g;
            g.accetta_generato(b[i]);
            assert(forzato(g) == -1); // token diverso da quello forzato: si lascia perdere
            g = salvata;
            assert(g.accetta_generato(FRASE[i]) == common_anticopia::NIENTE);
        }
        assert(forzato(g) == -1);
    };

    g.accetta_generato(APRE);
    assert(copia() == common_anticopia::DEVIA);
    segui();
    for (size_t i = 0; i < 1000; i++) { // dopo la deviazione il testo nuovo passa
        assert(g.accetta_generato(b[i]) == common_anticopia::NIENTE);
    }
    p = 0;
    // la finestra è piena di testo nuovo: la copia deve arrivare alla soglia
    size_t n = 0;
    while (g.accetta_generato(a[p++]) == common_anticopia::NIENTE) {
        n++;
    }
    assert(n + 1 >= (size_t) (0.9 * w) && n + 1 <= w);
    segui();
    assert(copia() == common_anticopia::CHIUDI); // due deviazioni, poi basta
    g.chiusa();
    g.accetta_generato(CHIUDE);
    g.accetta_generato(APRE); // ragionamento nuovo: si riparte
    p = 0;
    assert(copia() == common_anticopia::DEVIA);
    // il ragionamento che si chiude durante la frase non lascia niente di forzato
    g.accetta_generato(FRASE[0]);
    g.accetta_generato(CHIUDE);
    assert(forzato(g) == -1);
    printf("deviazione: ok\n");
}

// LLAMA_Z6_ANTICOPIA_RIGA: la frase della deviazione aspetta la fine della riga, al massimo n token
static void prova_riga() {
    const auto a = testo(3000, 1);
    const auto b = testo(3000, 2);
    const size_t w = parametri().finestra;

    { // variabile spenta: come prima, alla decisione la frase è forzata subito
        auto g = guardia_r({ a }, 0);
        g.accetta_generato(APRE);
        size_t p = 0;
        common_anticopia::esito e = common_anticopia::NIENTE;
        for (size_t i = 0; i < w; i++) {
            e = g.accetta_generato(a[p++]);
        }
        assert(e == common_anticopia::DEVIA && p == w);
        assert(forzato(g) == FRASE[0]);
    }
    { // taglio a metà riga: la frase aspetta il fine riga, intanto niente è forzato
        auto g = guardia_r({ a }, 8);
        g.accetta_generato(APRE);
        size_t p = 0;
        while (!g.in_attesa()) {
            assert(g.accetta_generato(a[p++]) == common_anticopia::NIENTE);
            assert(p <= w + 8);
        }
        assert(p == w);
        assert(forzato(g) == -1);
        assert(g.accetta_generato(a[p++]) == common_anticopia::NIENTE);
        assert(g.accetta_generato(a[p++]) == common_anticopia::NIENTE);
        assert(forzato(g) == -1 && g.in_attesa());
        assert(g.accetta_generato(NL) == common_anticopia::DEVIA);
        assert(!g.in_attesa() && forzato(g) == FRASE[0]);
        for (size_t i = 0; i < FRASE.size(); i++) {
            assert(forzato(g) == FRASE[i]);
            assert(g.accetta_generato(FRASE[i]) == common_anticopia::NIENTE);
        }
        assert(forzato(g) == -1);
    }
    { // riga che non finisce entro n: alla soglia di token la frase parte lo stesso
        auto g = guardia_r({ a }, 3);
        g.accetta_generato(APRE);
        size_t p = 0;
        while (!g.in_attesa()) {
            g.accetta_generato(a[p++]);
        }
        for (int i = 0; i < 2; i++) {
            assert(g.accetta_generato(a[p++]) == common_anticopia::NIENTE);
            assert(forzato(g) == -1 && g.in_attesa());
        }
        assert(g.accetta_generato(a[p++]) == common_anticopia::DEVIA);
        assert(!g.in_attesa() && forzato(g) == FRASE[0]);
    }
    { // blocco di codice aperto: alla fine riga prima si forza la chiusura del blocco, poi la frase
        auto g = guardia_r({ a }, 8);
        g.accetta_generato(APRE);
        g.accetta_generato(FENCE);
        size_t p = 0;
        while (!g.in_attesa()) {
            g.accetta_generato(a[p++]);
        }
        assert(g.accetta_generato(NL) == common_anticopia::DEVIA);
        assert(forzato(g) == FENCE);
        assert(g.accetta_generato(FENCE) == common_anticopia::NIENTE);
        for (size_t i = 0; i < FRASE.size(); i++) {
            assert(forzato(g) == FRASE[i]);
            assert(g.accetta_generato(FRASE[i]) == common_anticopia::NIENTE);
        }
        assert(forzato(g) == -1);
    }
    { // blocco aperto e riga non finita entro n: si termina la riga, si chiude il blocco, poi la frase
        auto g = guardia_r({ a }, 2);
        g.accetta_generato(APRE);
        g.accetta_generato(FENCE);
        size_t p = 0;
        while (!g.in_attesa()) {
            g.accetta_generato(a[p++]);
        }
        assert(g.accetta_generato(a[p++]) == common_anticopia::NIENTE);
        assert(g.accetta_generato(a[p++]) == common_anticopia::DEVIA);
        assert(forzato(g) == NL);
        assert(g.accetta_generato(NL) == common_anticopia::NIENTE);
        assert(forzato(g) == FENCE);
        assert(g.accetta_generato(FENCE) == common_anticopia::NIENTE);
        for (size_t i = 0; i < FRASE.size(); i++) {
            assert(forzato(g) == FRASE[i]);
            assert(g.accetta_generato(FRASE[i]) == common_anticopia::NIENTE);
        }
        assert(forzato(g) == -1);
    }
    { // salvataggio e ripristino mentre aspetta: la copia tiene lo stato dell'attesa, come le bozze a ogni passo
        auto g = guardia_r({ a }, 8);
        g.accetta_generato(APRE);
        size_t p = 0;
        while (!g.in_attesa()) {
            g.accetta_generato(a[p++]);
        }
        assert(g.accetta_generato(a[p++]) == common_anticopia::NIENTE);
        assert(g.accetta_generato(a[p++]) == common_anticopia::NIENTE);
        common_anticopia salvata = g;
        for (size_t i = 0; i < 3; i++) { // bozza sbagliata: l'attesa avanza, ma si ripristina
            g.accetta_generato(b[i]);
            assert(g.in_attesa());
        }
        g = salvata;
        assert(g.in_attesa());
        auto riferimento = salvata;
        assert(g.accetta_generato(NL) == riferimento.accetta_generato(NL));
        assert(forzato(g) == forzato(riferimento));
        assert(g.accetta_generato(FRASE[0]) == riferimento.accetta_generato(FRASE[0]));
        assert(forzato(g) == forzato(riferimento));
    }
    printf("riga: ok\n");
}

// dentro common_sampler: la chiusura passa davvero dal campionatore del ragionamento, anche senza tetto e senza strumenti
static void prova_campionatore(const char * vocab_file) {
    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_file, mparams);
    assert(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    common_params_sampling sp;
    sp.no_perf                 = true;
    sp.reasoning_budget_tokens = -1;
    sp.reasoning_budget_start  = common_tokenize(vocab, "[THINK]",   false, true);
    sp.reasoning_budget_end    = { common_tokenize(vocab, "[/THINK]", false, true) };
    sp.reasoning_budget_forced = common_tokenize(vocab, "\nbasta[/THINK]", false, true);

    std::string lungo;
    for (int i = 0; i < 400; i++) {
        lungo += "passo " + std::to_string(i * 7919 % 1000) + " però va verificato; ";
    }
    const llama_tokens ragionamento = common_tokenize(vocab, lungo, false, true);
    assert(ragionamento.size() > 1000);

    auto apri = [&](common_sampler * s, bool generato) {
        for (auto t : sp.reasoning_budget_start) {
            common_sampler_accept(s, t, generato);
        }
    };

    for (const bool con_passato : { true, false }) {
        sp.anticopia = 1;
        common_sampler * s = common_sampler_init(model, sp);
        assert(s);
        if (con_passato) {
            apri(s, false);
            for (auto t : ragionamento) {
                common_sampler_accept(s, t, false);
            }
            for (auto t : sp.reasoning_budget_end[0]) {
                common_sampler_accept(s, t, false);
            }
        }
        apri(s, true);
        size_t n = 0;
        for (; n < 1000; n++) {
            common_sampler_accept(s, ragionamento[n], true);
            // la chiusura a mano riesce solo se il ragionamento è ancora aperto: la provo su una copia
            common_sampler * c = common_sampler_clone(s);
            const bool aperto = common_sampler_reasoning_budget_force(c);
            common_sampler_free(c);
            if (!aperto) {
                break;
            }
        }
        if (con_passato) {
            // può scattare qualche token dopo la finestra, per non tagliare un carattere a metà
            assert(n + 1 >= 256 && n + 1 <= 260);
        } else {
            assert(n == 1000);
        }
        common_sampler_free(s);
    }
    // deviazione: la frase esce dal campionatore, il ragionamento resta aperto e la finestra riparte da zero
    {
        sp.anticopia = 4;
        const llama_tokens frase = common_tokenize(vocab, common_anticopia_get_params().messaggio, false, true);
        assert(frase.size() > 5);
        common_sampler * s = common_sampler_init(model, sp);
        apri(s, false);
        for (auto t : ragionamento) {
            common_sampler_accept(s, t, false);
        }
        for (auto t : sp.reasoning_budget_end[0]) {
            common_sampler_accept(s, t, false);
        }
        apri(s, true);
        size_t n_chiuso = 0;
        for (size_t n = 0, p = 0; n < 1000 && !n_chiuso; n++) {
            const bool nella_frase = n >= 256 && n < 256 + frase.size();
            common_sampler * c = common_sampler_clone(s); // il server la rifà a ogni passo con le bozze
            common_sampler_accept(c, nella_frase ? frase[n - 256] : ragionamento[p++], true);
            common_sampler_copy(c, s);
            if (!common_sampler_reasoning_budget_force(c)) {
                n_chiuso = n + 1;
            }
            common_sampler_free(c);
        }
        // 256 token ricopiati, la frase, altri 256 e si chiude (qualche token di gioco per i caratteri interi)
        assert(common_anticopia_get_params().deviazioni == 1);
        assert(n_chiuso >= 512 + frase.size() && n_chiuso <= 512 + frase.size() + 8);
        common_sampler_free(s);
    }
    llama_model_free(model);
    printf("campionatore: ok\n");
}

// con LLAMA_Z6_ANTICOPIA_RIGA attivo (modalità «riga» di main): il campionatore salva e ripristina durante l'attesa,
// come fa con le bozze a ogni passo; il testo di copia è solo ASCII, così la guardia scatta esattamente a 256 token
// nei vocabolari veri l'a capo e ``` stanno attaccati ad altro: «;\n», «{\n», «```\n»
static void prova_riga_vocabolario(const char * vocab_file) {
    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_file, mparams);
    assert(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    common_anticopia_params par;
    par.modo       = 4;
    par.finestra   = 64;
    par.deviazioni = 1;
    par.riga       = 40;
    const auto inizio = common_tokenize(vocab, "INIZIO ", false, true);
    const auto fine   = common_tokenize(vocab, " FINE", false, true);
    const auto frase  = common_tokenize(vocab, "\n\nAspetta.", false, true);

    std::string copia;
    for (int i = 0; i < 60; i++) {
        copia += "passo " + std::to_string(i * 7919 % 1000) + " va verificato, ";
    }

    int attaccati = 0;
    for (const bool codice : { false, true }) {
        common_anticopia g(vocab, par, inizio, { fine }, frase);
        const std::string testo = (codice ? "```cpp\n" : "") + copia + "x = 1;\n" + copia;
        const auto token = common_tokenize(vocab, testo, false, true);
        for (const auto & s : { inizio, token, fine }) {
            for (auto t : s) { g.accetta_prompt(t); }
        }
        for (auto t : inizio) { g.accetta_generato(t); }
        std::string scritto;
        bool deviato = false;
        for (auto t : token) {
            const bool attesa = g.in_attesa();
            scritto += common_token_to_piece(vocab, t, true);
            if (g.accetta_generato(t) == common_anticopia::DEVIA) {
                assert(attesa);
                deviato = true;
                break;
            }
        }
        assert(deviato);
        // finestra piena dopo 64 token: la riga lunga non finisce entro 40, la frase parte lo stesso e chiude il codice
        assert(g.devia_ora());
        std::string forzato;
        while (g.devia_ora()) {
            std::vector<llama_token_data> dati;
            for (llama_token t = 0; t < llama_vocab_n_tokens(vocab); t++) { dati.push_back({ t, 0.0f, 0.0f }); }
            llama_token_data_array cur = { dati.data(), dati.size(), -1, false };
            g.applica(&cur);
            llama_token scelto = LLAMA_TOKEN_NULL;
            for (const auto & d : dati) { if (d.logit == 0.0f) { assert(scelto == LLAMA_TOKEN_NULL); scelto = d.id; } }
            forzato += common_token_to_piece(vocab, scelto, true);
            g.accetta_generato(scelto);
        }
        assert(forzato == (codice ? "\n```\n\nAspetta." : "\n\nAspetta."));
    }

    // la riga finisce entro il limite, con l'a capo attaccato al punto e virgola
    for (const char * fine_riga : { ";\n", " {\n", ".\n\n" }) {
        common_anticopia g(vocab, par, inizio, { fine }, frase);
        const auto token = common_tokenize(vocab, copia, false, true);
        for (const auto & s : { inizio, token, fine }) {
            for (auto t : s) { g.accetta_prompt(t); }
        }
        for (auto t : inizio) { g.accetta_generato(t); }
        size_t i = 0;
        while (!g.in_attesa()) { assert(i < token.size()); assert(g.accetta_generato(token[i++]) == common_anticopia::NIENTE); }
        const auto resto = common_tokenize(vocab, std::string("int a = 1") + fine_riga, false, true);
        attaccati += resto.back() != common_tokenize(vocab, "\n", false, true).back();
        for (size_t k = 0; k < resto.size(); k++) {
            const auto e = g.accetta_generato(resto[k]);
            assert(e == (k + 1 == resto.size() ? common_anticopia::DEVIA : common_anticopia::NIENTE));
        }
    }
    llama_model_free(model);
    printf("riga col vocabolario: ok, a capo attaccato in %d casi su 3\n", attaccati);
}

static void prova_campionatore_riga(const char * vocab_file) {
    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_file, mparams);
    assert(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    common_params_sampling sp;
    sp.no_perf                 = true;
    sp.reasoning_budget_tokens = -1;
    // tag distinti dal fine riga sintetico: con il tag di fine «\n» il token di fine riga chiuderebbe il ragionamento
    sp.reasoning_budget_start  = common_tokenize(vocab, "INIZIO ", false, true);
    sp.reasoning_budget_end    = { common_tokenize(vocab, " FINE", false, true) };
    sp.reasoning_budget_forced = common_tokenize(vocab, "\nbasta", false, true);
    sp.anticopia = 4;

    std::string lungo;
    for (int i = 0; i < 400; i++) {
        lungo += "passo " + std::to_string(i * 7919 % 1000) + " va verificato; ";
    }
    const llama_tokens ragionamento = common_tokenize(vocab, lungo, false, true);
    assert(ragionamento.size() > 1000);
    const llama_tokens frase = common_tokenize(vocab, common_anticopia_get_params().messaggio, false, true);
    const llama_tokens nl = common_tokenize(vocab, "\n", false, true);
    assert(nl.size() == 1);
    assert(common_anticopia_get_params().riga == 4);
    assert(common_anticopia_get_params().deviazioni == 1);

    auto apri = [&](common_sampler * s, bool generato) {
        for (auto t : sp.reasoning_budget_start) {
            common_sampler_accept(s, t, generato);
        }
    };

    size_t atteso = 0;
    for (const bool con_bozze : { false, true }) {
        common_sampler * s = common_sampler_init(model, sp);
        assert(s);
        apri(s, false);
        for (auto t : ragionamento) {
            common_sampler_accept(s, t, false);
        }
        for (auto t : sp.reasoning_budget_end[0]) {
            common_sampler_accept(s, t, false);
        }
        apri(s, true);

        // 256 token di copia, il fine riga (fa partire la frase dopo l'attesa), la frase, altri token di copia:
        // la seconda copia piena chiude il ragionamento, perché la deviazione è già stata usata
        size_t n_chiuso = 0;
        size_t p = 0;
        size_t nella_frase = 0;
        for (size_t n = 0; n < 2000 && !n_chiuso; n++) {
            llama_token t;
            if (n < 256) {
                t = ragionamento[p++];
            } else if (n == 256) {
                t = nl[0];
            } else if (nella_frase < frase.size()) {
                t = frase[nella_frase++];
            } else {
                t = ragionamento[p++];
            }
            if (con_bozze) {
                // il server clona e ripristina a ogni passo con le bozze: la bozza sbagliata non deve cambiare niente
                common_sampler * salvata = common_sampler_clone(s);
                common_sampler_accept(s, ragionamento[1500], true);
                common_sampler_copy(salvata, s);
                common_sampler_free(salvata);
            }
            common_sampler_accept(s, t, true);
            common_sampler * c = common_sampler_clone(s);
            if (!common_sampler_reasoning_budget_force(c)) {
                n_chiuso = n + 1;
            }
            common_sampler_free(c);
        }
        assert(n_chiuso > 0);
        assert(n_chiuso >= 513 + frase.size() && n_chiuso <= 513 + frase.size() + 8);
        if (!atteso) {
            atteso = n_chiuso;
        } else {
            assert(n_chiuso == atteso); // le bozze non cambiano la decisione
        }
        common_sampler_free(s);
    }
    llama_model_free(model);
    printf("campionatore riga: ok\n");
}

static std::string parole(size_t n, uint32_t seme) {
    std::mt19937 rng(seme);
    std::string r;
    for (size_t i = 0; i < n; i++) {
        r += "p" + std::to_string(rng() % 3000) + (i % 9 == 8 ? "\n" : " ");
    }
    return r;
}

static common_chat_msg utente(const std::string & t) {
    common_chat_msg m;
    m.role    = "user";
    m.content = t;
    return m;
}

static common_chat_msg assistente(const std::string & ragionamento, bool vuoto = false) {
    common_chat_msg m;
    m.role              = "assistant";
    m.reasoning_content = ragionamento;
    if (!vuoto) {
        m.tool_calls.push_back({ "run_command", "{}", "1" });
    }
    return m;
}

static std::vector<std::string> sfrondati(std::vector<common_chat_msg> m, size_t * n = nullptr, float quota = 0.0f) {
    const size_t k = common_anticopia_sfronda(m, quota);
    if (n) {
        *n = k;
    }
    std::vector<std::string> r;
    for (const auto & x : m) {
        if (x.role == "assistant") {
            r.push_back(x.reasoning_content);
        }
    }
    return r;
}

static void prova_sfronda() {
    const auto a = parole(500, 1);
    const auto b = parole(500, 2);
    const auto c = parole(500, 3);
    const auto u = utente(a);

    using V = std::vector<std::string>;
    size_t n = 0;
    assert(sfrondati({ u, assistente(a), assistente(b) }, &n) == V({ a, b }) && n == 0);
    assert(sfrondati({ u, assistente(a), assistente(a) }, &n) == V({ a, "[...]" + a.substr(a.find_last_not_of(" \n") + 1) }) && n == 1);
    // la prima volta resta, anche quando le copie sono molte; resta anche tutto il testo nuovo attorno
    {
        const auto r = sfrondati({ u, assistente(a), assistente("Prima. " + a + b), assistente(a + "fine"), assistente(c) }, &n);
        assert(n == 2 && r[0] == a && r[3] == c);
        assert(r[1].substr(0, 12) == "Prima. [...]" && r[1].find(b.substr(1)) != std::string::npos && r[1].size() < b.size() + 40);
        assert(r[2].substr(0, 5) == "[...]" && r[2].size() < 30);
    }
    // pezzi brevi restano; due pezzi lunghi separati da un ritocco si tolgono insieme
    {
        const size_t meta = a.find(' ', a.size() / 2) + 1;
        const auto breve = a.substr(0, a.find(' ', 60) + 1);
        assert(sfrondati({ u, assistente(a), assistente(breve + b) }) == V({ a, breve + b }));
        const auto r = sfrondati({ u, assistente(a), assistente(a.substr(0, meta) + "ritocco di tre parole " + a.substr(meta)) }, &n);
        assert(n == 1 && r[1].substr(0, 5) == "[...]" && r[1].size() < 10);
    }
    // UTF-8 e spazi strani non rompono niente
    assert(sfrondati({ u, assistente("però\u00a0così  \t\n è"), assistente("") }) == V({ "però\u00a0così  \t\n è", "" }));

    // quota minima: 100 parole copiate su 600 restano, 500 su 600 no; una copia lasciata nella storia si riconosce lo stesso dopo
    {
        const auto poche = a.substr(0, a.find(' ', a.size() / 5) + 1); // un quinto di a
        auto r = sfrondati({ u, assistente(a), assistente(poche + b), assistente(a) }, &n, 0.3f);
        assert(n == 1 && r[0] == a && r[1] == poche + b && r[2].substr(0, 5) == "[...]" && r[2].size() < 10);
        r = sfrondati({ u, assistente(a), assistente(poche + b), assistente(a) }, &n, 0.1f);
        assert(n == 2 && r[1].substr(0, 5) == "[...]" && r[1].size() < b.size() + 10);
        assert(sfrondati({ u, assistente(a), assistente(poche + b), assistente(poche + b) }, &n, 0.3f)[2].size() < 10 && n == 1);
        assert(sfrondati({ u, assistente(a), assistente(poche + b), assistente(a + " " + c) }, &n, 1.0f) == V({ a, poche + b, a + " " + c }) && n == 0);
        assert(sfrondati({ u, assistente(a), assistente(a) }, &n, 1.0f)[1].size() < 10 && n == 1);
    }

    // prefisso stabile: un messaggio non cambia più quando la conversazione si allunga
    std::mt19937 rng(7);
    for (int giro = 0; giro < 200; giro++) {
        const float quota = giro % 4 * 0.25f;
        std::vector<common_chat_msg> m = { u };
        V prima;
        for (int t = 0; t < 20; t++) {
            std::string testo = parole(50 + rng() % 200, rng());
            if (t > 0 && rng() % 2) {
                const auto & s = m[1 + rng() % (m.size() - 1)].reasoning_content;
                testo.insert(rng() % 2 ? 0 : testo.size(), s.substr(rng() % s.size()));
            }
            m.push_back(assistente(testo));
            const V ora = sfrondati(m, nullptr, quota);
            assert(std::equal(prima.begin(), prima.end(), ora.begin()));
            prima = ora;
        }
        // sfrondare due volte non toglie altro testo nuovo: la seconda passata lascia almeno i segni
        for (const auto & x : prima) {
            assert(!x.empty());
        }
    }
    printf("sfronda: ok\n");
}

static void prova_sfronda_min_resto() {
    const auto u = utente("fai");

    // Tutto copiato e soglia 16: il ragionamento diventa vuoto, ma il messaggio conserva tutto il resto.
    {
        const auto a = parole(500, 1);
        auto msgs = std::vector<common_chat_msg>{ u, assistente(a), assistente(a) };
        msgs[2].content = "contenuto";
        const auto prima = msgs[2];
        assert(common_anticopia_sfronda(msgs, 0.0f, 16) == 1);
        assert(msgs[1].reasoning_content == a);
        assert(msgs[2].reasoning_content.empty());
        assert(msgs[2].content == prima.content);
        assert(msgs[2].content_parts == prima.content_parts);
        assert(msgs[2].tool_calls == prima.tool_calls);
    }

    // Le parole rimaste sono esattamente tre: alla soglia 3 resta il testo, alla soglia 4 diventa vuoto.
    const auto base = parole(100, 21);
    const std::string nuovo = "uno due tre";
    const auto con_nuovo = base + " " + nuovo;
    {
        auto msgs = std::vector<common_chat_msg>{ u, assistente(base), assistente(con_nuovo) };
        assert(common_anticopia_sfronda(msgs, 0.0f, 3) == 1);
        assert(msgs[2].reasoning_content.find(nuovo) != std::string::npos);
    }
    {
        auto msgs = std::vector<common_chat_msg>{ u, assistente(base), assistente(con_nuovo) };
        assert(common_anticopia_sfronda(msgs, 0.0f, 4) == 1);
        assert(msgs[2].reasoning_content.empty());
    }

    // Se quota impedisce l'accorciamento, la soglia alta non svuota nulla.
    {
        auto msgs = std::vector<common_chat_msg>{ u, assistente(base), assistente(con_nuovo) };
        assert(common_anticopia_sfronda(msgs, 1.0f, 1000) == 0);
        assert(msgs[2].reasoning_content == con_nuovo);
    }

    // Il prefisso non cambia quando si aggiungono messaggi successivi.
    {
        const auto a = parole(100, 31);
        const auto b = parole(100, 32);
        const std::vector<common_chat_msg> tutti = {
            u, assistente(a), assistente(a), utente("ancora"), assistente(a + " " + b), assistente(b)
        };
        for (size_t k = 1; k <= tutti.size(); k++) {
            auto prefisso = std::vector<common_chat_msg>(tutti.begin(), tutti.begin() + k);
            auto completo = tutti;
            common_anticopia_sfronda(prefisso, 0.0f, 16);
            common_anticopia_sfronda(completo, 0.0f, 16);
            for (size_t i = 0; i < k; i++) {
                assert(prefisso[i] == completo[i]);
            }
        }
    }

    // Il secondo ragionamento viene svuotato, ma il terzo deve ancora riconoscerne il testo unico.
    {
        const auto a = parole(100, 41);
        const auto unico = parole(30, 42);
        const auto secondo = a + " " + unico;
        auto msgs = std::vector<common_chat_msg>{ u, assistente(a), assistente(secondo), assistente(unico) };
        assert(common_anticopia_sfronda(msgs, 0.0f, 100) == 2);
        assert(msgs[2].reasoning_content.empty());
        assert(msgs[3].reasoning_content.empty());
    }
    printf("sfronda min_resto: ok\n");
}

// Z6 (L19): i primi k candidati sono quelli di std::partial_sort, nello stesso ordine, anche con molti pari merito
static void prova_scelta_veloce() {
    std::mt19937 rng(4711);
    std::normal_distribution<float> gauss(0.0f, 4.0f);
    std::vector<llama_token_data> scelti;
    size_t n_prove = 0;
    for (const int32_t n : { 41, 129, 1000, 4096, 49152, 262144 }) {
        for (const int32_t k : { 1, 10, 40, 128 }) {
            if (k >= n) {
                continue;
            }
            for (const float passo : { 0.0f, 0.001f, 0.5f, 4.0f }) { // 0: valori qualsiasi, altrimenti multipli del passo (pari merito)
                for (int forma = 0; forma < 3; forma++) {
                    std::vector<float> logits(n);
                    for (int32_t i = 0; i < n; i++) {
                        float x = gauss(rng);
                        x = passo > 0.0f ? passo*std::round(x/passo) : x;
                        logits[i] = forma == 1 ? x + 0.001f*i : forma == 2 && i % 3 != 0 ? -INFINITY : x; // 1: crescenti, 2: molti esclusi
                    }
                    std::vector<llama_token_data> tutti(n);
                    for (int32_t i = 0; i < n; i++) {
                        tutti[i] = { i, logits[i], 0.0f };
                    }
                    std::partial_sort(tutti.begin(), tutti.begin() + k, tutti.end(), [](const auto & x, const auto & y) { return x.logit > y.logit; });
                    common_primi_k(logits.data(), n, k, scelti);
                    assert(scelti.size() == (size_t) k);
                    for (int32_t i = 0; i < k; i++) {
                        assert(scelti[i].id == tutti[i].id && scelti[i].logit == tutti[i].logit);
                    }
                    n_prove++;
                }
            }
        }
    }

    // quanto costa sul vocabolario intero
    std::vector<float> logits(262144);
    for (float & x : logits) {
        x = gauss(rng);
    }
    const int64_t t0 = ggml_time_us();
    for (int i = 0; i < 200; i++) {
        common_primi_k(logits.data(), (int32_t) logits.size(), 40, scelti);
    }
    printf("scelta veloce: %zu prove uguali a std::partial_sort, %.3f ms su 262144 logit\n", n_prove, (ggml_time_us() - t0)/200.0/1000.0);
}

// le azioni ripetute di fila con lo stesso esito: restano le prime, con la nota nell'ultimo esito
static void prova_comprimi() {
    std::vector<common_chat_msg> msgs;
    auto messaggio = [&](const std::string & ruolo, const std::string & testo) {
        common_chat_msg m;
        m.role    = ruolo;
        m.content = testo;
        msgs.push_back(m);
    };
    auto azione = [&](const std::string & argomenti, const std::string & esito, const std::string & ragionamento) {
        messaggio("assistant", "");
        msgs.back().reasoning_content = ragionamento;
        common_chat_tool_call c;
        c.name      = "run_command";
        c.arguments = argomenti;
        c.id        = "c" + std::to_string(msgs.size());
        msgs.back().tool_calls.push_back(c);
        messaggio("tool", esito);
        msgs.back().tool_call_id = c.id;
    };
    const std::string nota = "[{n} volte, sempre così, {n}]";
    auto comprimi = [&](size_t massimo, size_t tolti) {
        auto res = msgs;
        const size_t n = common_anticopia_comprimi(res, massimo, nota);
        assert(n == tolti);
        return res;
    };

    messaggio("user", "fai");
    azione("ls", "a b", "guardo");
    azione("ls", "a b", "riguardo");
    assert(comprimi(2, 0).size() == msgs.size()); // due volte: non cambia niente
    assert(comprimi(2, 0).back().content == "a b");
    azione("ls", "a b c", "ancora");              // esito diverso
    azione("cat x", "negato", "leggo x");
    for (int i = 0; i < 4; i++) {
        azione("cat x", "negato", "leggo x, di nuovo " + std::to_string(i));
    }
    const size_t prima = msgs.size();
    auto r = comprimi(2, 3);
    assert(r.size() == prima - 6 && r.back().content == "negato\n\n[5 volte, sempre così, 5]");
    assert(r[r.size() - 2].reasoning_content == "leggo x, di nuovo 0" && r[r.size() - 3].content == "negato");
    assert(comprimi(1, 5).back().content == "negato\n\n[5 volte, sempre così, 5]"); // toglie anche il secondo ls

    messaggio("user", "riprova"); // interrompe la serie
    azione("cat x", "negato", "riprovo");
    azione("cat x", "negato", "riprovo");
    r = comprimi(2, 3);
    assert(r.back().content == "negato" && r[r.size() - 5].role == "user" && r[r.size() - 6].content == "negato\n\n[5 volte, sempre così, 5]");

    // un esito a pezzi, e più chiamate in un messaggio
    for (int i = 0; i < 3; i++) {
        azione("due", "", "");
        msgs[msgs.size() - 2].tool_calls.push_back(msgs[msgs.size() - 2].tool_calls[0]);
        common_chat_msg_content_part parte;
        parte.type = "text";
        parte.text = "primo";
        msgs.back().content_parts.push_back(parte);
        messaggio("tool", "secondo");
        msgs.back().content_parts.push_back(parte);
        msgs.back().content.clear();
    }
    r = comprimi(2, 4);
    assert(r.back().content_parts.size() == 2 && r.back().content_parts[1].text == "[3 volte, sempre così, 3]");
    assert(r[r.size() - 2].content_parts.size() == 1);

    // allungando la storia cambia solo la nota
    const auto tutti = msgs;
    for (size_t n = 1; n <= tutti.size(); n++) {
        if (n < tutti.size() && tutti[n].role == "tool") {
            continue; // una richiesta non finisce a metà degli esiti
        }
        msgs.assign(tutti.begin(), tutti.begin() + n);
        auto a = msgs;
        auto b = tutti;
        common_anticopia_comprimi(a, 2, "");
        common_anticopia_comprimi(b, 2, "");
        assert(a.size() <= b.size());
        for (size_t i = 0; i + 1 < a.size(); i++) {
            assert(a[i].role == b[i].role && a[i].reasoning_content == b[i].reasoning_content && a[i].tool_call_id == b[i].tool_call_id);
        }
    }
    printf("azioni ripetute: ok\n");
}

int main(int argc, char ** argv) {
    // il secondo argomento «riga» attiva LLAMA_Z6_ANTICOPIA_RIGA prima della prima lettura dei parametri e sostituisce
    // il prova_campionatore standard con prova_campionatore_riga
    const bool modalita_riga = argc > 2 && std::string(argv[2]) == "riga";
#ifdef _WIN32
    _putenv_s("LLAMA_Z6_ANTICOPIA_FINESTRA", "256");
    if (modalita_riga) {
        _putenv_s("LLAMA_Z6_ANTICOPIA_RIGA", "4");
    }
#else
    setenv("LLAMA_Z6_ANTICOPIA_FINESTRA", "256", 1);
    if (modalita_riga) {
        setenv("LLAMA_Z6_ANTICOPIA_RIGA", "4", 1);
    }
#endif
    prova_guardia();
    prova_deviazione();
    prova_riga();
    prova_sfronda();
    prova_sfronda_min_resto();
    prova_comprimi();
    prova_scelta_veloce();
    if (argc > 1 && modalita_riga) {
        prova_riga_vocabolario(argv[1]);
        prova_campionatore_riga(argv[1]);
    } else if (argc > 1) {
        prova_campionatore(argv[1]);
    }
    return 0;
}
