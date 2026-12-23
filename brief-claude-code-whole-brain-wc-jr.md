# Brief per Claude Code — Whole-brain Wilson–Cowan vs Jansen–Rit

Data: 2026-12-23  
Progetto: esame magistrale di Computational Neuroscience con prof. D'Onofrio  
Studente: Pietro Mihelj

## 0. Istruzione principale per Claude Code

Aiuta Pietro a costruire il codice in modo incrementale, verificabile e scientificamente difendibile. Non trasformare il progetto in un paper, non aggiungere assi sperimentali non richiesti e non presentare come novità ciò che è già in letteratura.

Priorità:

1. codice chiaro, modulare, testabile;
2. stessa pipeline per Wilson–Cowan e Jansen–Rit;
3. baseline e controlli prima delle modifiche;
4. ogni risultato deve poter essere riprodotto da configurazione + seed;
5. separare chiaramente dinamica cerebrale, modello di osservazione EEG, feature, fitting e validazione;
6. segnalare esplicitamente assunzioni, parametri fissati, parametri appresi e limiti di identificabilità.

Pietro lavora su Linux/Fedora, PC con Ryzen 9 7900, 64 GB RAM, RTX 5080. Preferisce capire il codice e le equazioni, non ricevere una scatola nera. Spiega le scelte importanti in modo concreto: input, calcoli, output, significato letterale dei termini.

Questo progetto è separato dal progetto hvEEGNet con la prof.ssa Cisotto. Non mescolarli.

---

## 1. Domanda scientifica

Domanda principale:

> Quali proprietà dell'EEG a riposo richiedono la specifica rete anatomica, e la risposta cambia tra Wilson–Cowan e Jansen–Rit?

Formulazione operativa:

> In un modello whole-brain con circa 68 regioni corticali, connettoma strutturale template, ritardi da distanza e leadfield approssimato, quali valori di pochi parametri globali permettono a Wilson–Cowan di produrre statistiche EEG comparabili a EEG reali a riposo? Cambiando solo il nodo in Jansen–Rit, nella stessa pipeline, quali vincoli parametrici cambiano, in che regime dinamico finiscono i due modelli, e quanto contano connettoma, ritardi e leadfield?

Obiettivo non è un digital twin individuale. Non abbiamo MRI/diffusione degli stessi soggetti EEG. È un modello di popolazione/gruppo vincolato da anatomia template.

Risultato negativo accettabile: se connettoma vero non batte surrogati/geometrico, o se Wilson–Cowan e Jansen–Rit sono indistinguibili sulle feature scelte, è comunque un risultato presentabile se controlli e validazione sono puliti.

---

## 2. Contesto didattico e vincoli

- A lezione sono stati visti modelli a 1–2 popolazioni, in particolare Wilson–Cowan.
- Il professore ha approvato in linea di principio un progetto multi-popolazione, chiedendo controllo letteratura e suggerendo più tipologie/modifiche perché è un esame magistrale.
- Wilson–Cowan è la base perché è il modello del corso.
- Jansen–Rit è il confronto forte perché è molto usato in letteratura whole-brain EEG.
- Non affermare che Wilson–Cowan whole-brain o Jansen–Rit whole-brain siano nuovi.
- Contributo difendibile: benchmark controllato, a pari gradi di libertà effettivi per quanto possibile, di due nodi neural-mass su spettri EEG, con validazione su connettività non fittata e null anatomici.

Tagli già decisi:

- niente normale vs anormale TUAB come asse principale;
- niente risoluzioni multiple 68/100/200 come asse principale;
- niente classi discrete di regioni come modifica principale;
- niente plasticità hebbiana sulle connessioni lunghe come prima modifica;
- niente fit individuale presentato come predizione del singolo soggetto;
- niente specparam come target principale di fit.

Modifica principale candidata, solo dopo baseline:

- eterogeneità da gradiente corticale sensoriale-associativo sulla scala temporale del nodo.

Plasticità omeostatica locale e classi di regioni sono alternative rimandate, non nucleo iniziale.

---

## 3. Dati EEG reali

Dataset principale candidato: **LEMON** (MPI Leipzig Mind-Brain-Body).

Motivazione:

- pubblico;
- soggetti sani;
- EEG resting;
- occhi aperti/chiusi separati;
- gruppo giovane disponibile;
- più pulito di TUAB per interpretare alpha/1/f.

Scelta iniziale:

- gruppo giovane;
- occhi chiusi;
- circa 50–150 soggetti utilizzabili;
- statistiche per soggetto e medie di gruppo;
- split-half ripetuto per stabilità/generalizzabilità di gruppo.

Attenzioni LEMON da verificare nel loader:

- 62 canali dichiarati, ma probabilmente 61 EEG sullo scalpo + VEOG;
- riferimento FCz da verificare nei file;
- blocchi occhi chiusi da circa 60 s;
- sampling rate alto, da downsample a 250 Hz o simile;
- preprocessing già disponibile o da fare: filtro, bad channels, artefatti, riferimento medio, selezione epoche.

TUAB/TUH:

- eventuale replica clinica successiva;
- non target principale perché “normale” significa referto clinico normale, non necessariamente soggetto sano;
- possibili confondenti: farmaci, sonnolenza, età, occhi aperti/chiusi, riferimenti diversi, procedure di attivazione.

Prima di LEMON/TUAB, la pipeline può essere testata su EEG generici già presenti sul PC di Pietro e su dati sintetici. Quei dati servono a far funzionare il codice, non per conclusioni finali.

---

## 4. Anatomia: atlante, connettoma, distanze, leadfield

Baseline anatomica:

- circa 68 regioni corticali, preferibilmente Desikan–Killiany o atlante compatibile con connettoma template disponibile;
- connettoma strutturale template medio, non individuale;
- matrice pesi \(C_{ij}\);
- matrice distanze \(D_{ij}\);
- ritardi \(\tau_{ij}=D_{ij}/v\), con \(v\) inizialmente fissata a valore fisiologico e sensibilità su pochi valori;
- leadfield template \(L_{ei}\): contributo regione \(i\) a elettrodo \(e\).

Decisioni da documentare nel codice/README:

- fonte atlante;
- fonte connettoma;
- definizione peso: streamline count, FA-weighted, log, normalizzazione;
- simmetrizzazione o meno;
- soglia/sparsità;
- normalizzazione righe/colonne;
- distanza: euclidea tra centroidi o lunghezza fibre;
- orientazione dipoli: normale alla superficie corticale, media per parcella;
- riferimento EEG modello identico a dati: per esempio average reference dopo proiezione;
- canali LEMON inclusi/esclusi e mapping verso leadfield.

Vincoli anatomici = atlante, connettoma, distanze/ritardi, leadfield.  
Vincoli parametrici/dinamici = \(G\), drive/input, scala temporale, regime.  
Modello di osservazione = leadfield + variabile EEG scelta + guadagno + fondo rumore + riferimento.

Non confondere queste tre categorie nei nomi di variabili, config e figure.

---

## 5. Nodi dinamici

### 5.1 Wilson–Cowan

Ogni regione \(i\) ha popolazioni eccitatoria \(E_i\) e inibitoria \(I_i\). Forma da fissare esplicitamente nel codice, per esempio:

\[
\tau_E \dot E_i = -E_i + S\left(w_{EE}E_i - w_{EI}I_i + G\sum_j C_{ij}E_j(t-\tau_{ij}) + P + \xi_i(t)\right)
\]

\[
\tau_I \dot I_i = -I_i + S\left(w_{IE}E_i - w_{II}I_i + Q + \xi'_i(t)\right)
\]

Decisioni da rendere esplicite:

- funzione \(S\): sigmoidale, parametri, range;
- valori standard \(w_{EE}, w_{EI}, w_{IE}, w_{II}\);
- rapporto \(\tau_I/\tau_E\) fissato o meno;
- scala temporale libera: moltiplicare coerentemente \(\tau_E,\tau_I\) per \(s_\tau\);
- input \(P,Q\): drive appreso solo su uno o combinazione dichiarata;
- rumore: dove entra, ampiezza, colore, indipendenza tra regioni;
- variabile EEG \(x_i(t)\): \(E_i\), input sinaptico netto a E, oppure \(E_i-I_i\). Non sono equivalenti. Scegliere una primaria e fare sensibilità sulle altre se tempo.

Punto critico: Wilson–Cowan può generare alpha localmente se scala temporale/input/pesi sono nel regime giusto; oppure oscillare veloce/gamma e produrre modi lenti tramite ritardi di rete; oppure stare a punto fisso rumoroso vicino a Hopf e amplificare rumore intorno ad alpha. Il fit da solo non dice quale meccanismo ha scelto: va diagnosticato.

Fare due fit separati dichiarati prima, se fattibile:

- Wilson–Cowan lento: range scala temporale compatibile con alpha locale;
- Wilson–Cowan veloce: range scala temporale più gamma, alpha eventualmente emergente da rete/ritardi.

Se fittano ugualmente bene, risultato: questi dati non distinguono le due ipotesi.

### 5.2 Jansen–Rit

Ogni regione è una colonna corticale con popolazioni piramidali, interneuroni eccitatori e inibitori; variabili tipo potenziali postsinaptici e firing rate tramite sigmoidale.

Decisioni da rendere esplicite:

- equazioni esatte e parametri standard \(A,B,a,b,C_1,\dots,C_4\);
- scala temporale libera: scalare coerentemente \(a,b\) o costanti sinaptiche equivalenti;
- drive/input medio appreso;
- accoppiamento tra regioni: quale variabile esce dal nodo e dove entra nel nodo target;
- variabile EEG primaria: differenza potenziali postsinaptici, per esempio \(y_1-y_2\) nella notazione scelta;
- rumore: dove entra e ampiezza.

Punto critico: Jansen–Rit con parametri standard produce alpha facilmente. Senza scala temporale libera in entrambi i modelli, il confronto è truccato.

### 5.3 Regime dinamico e Hopf

Non forzare in anticipo ciclo limite o punto fisso rumoroso. Lasciare regime libero nel fit principale, ma riportare sempre:

- regime finale: punto fisso stabile, risonanza rumorosa vicino a Hopf, ciclo limite;
- smorzamento relativo del modo dominante:

\[
-\frac{\Re(\lambda)}{|\Im(\lambda)|}
\]

dove \(\lambda\) è autovalore/modo dominante linearizzato. Valori grandi = molto stabile; vicino a zero = vicino a Hopf; negativo = oltre Hopf.

Confronto secondario, se tempo: pari smorzamento relativo, per isolare effetto del nodo dal regime.

Non confrontare drive grezzo tra Wilson–Cowan e Jansen–Rit: unità diverse. Confrontare ruoli: accoppiamento effettivo, drive normalizzato rispetto a biforcazione, scala temporale, smorzamento, frequenza dominante.

---

## 6. Modello di osservazione EEG

Forma base:

\[
EEG_e(t)=g\sum_i L_{ei}x_i(t)+\epsilon_e(t)
\]

dove:

- \(e\): elettrodo;
- \(i\): regione;
- \(L_{ei}\): leadfield;
- \(x_i(t)\): variabile regionale scelta per generare EEG;
- \(g\): guadagno globale unico;
- \(\epsilon_e(t)\): fondo rumore/osservazione.

Regole:

- un solo guadagno globale; guadagno per canale cancellerebbe topografia;
- fondo piatto = 1 parametro; fondo \(1/f^\chi\) = 2 parametri;
- riportare quanta potenza spiega il fondo: può assorbire quasi tutto;
- in regime lineare fissare \(\sigma=1\) o dichiarare ridondanza tra rumore dinamico e guadagno;
- fondo indipendente tra sensori riduce anche coerenza immaginaria: tenerlo fisso dal fit spettrale alla validazione connettività;
- riferimento EEG identico in dati e modello;
- orientazione dipoli e cancellazioni nei solchi contano: media per parcella dei dipoli orientati normalmente alla superficie, se possibile.

Parametri liberi realistici baseline:

1. \(G\): forza connessioni;
2. drive/input medio;
3. scala temporale;
4. guadagno globale;
5. fondo rumore piatto.

Totale circa cinque. Guadagno/fondo sono osservazione, non dinamica cerebrale. Fittarli insieme alla dinamica, con ciclo interno: per ogni \((G,\text{drive},\tau)\), ottimizzare guadagno/fondo. Senza fondo, guadagno nel log-spettro è offset analitico pari a residuo medio pesato.

---

## 7. Feature, fit e validazione

### Fit principale

Target: **log-spettro EEG per canale**, circa 2–30 Hz.

Motivazione:

- contiene potenza lenta/veloce, picco alpha, forma 1/f, topografia;
- log perché potenza EEG varia su scale enormi;
- pesare frequenze in modo che beta non domini solo perché ha più bin;
- dichiarare metrica primaria e pesi prima del fit finale.

Non usare come target separati spettro + potenza banda + alpha posteriore + specparam + topografie: sono quasi la stessa informazione riscritta.

Specparam, alpha posteriore, rapporti banda: solo descrittivi/interpretativi.

### Validazione

Validazione su:

- split-half ripetuto dei soggetti: fit su metà A, valutazione su metà B; confrontare errore modello con distanza A–B;
- connettività EEG non fittata: metrica primaria dichiarata, per esempio parte immaginaria della coerenza alpha o dwPLI alpha/beta;
- prima verificare riproducibilità split-half della metrica di connettività. Se topografia connettività non è riproducibile tra metà dati, validazione è rumore.

Attenzione volume conduction:

- coerenza ordinaria e correlazioni lag-zero sono contaminate;
- parte immaginaria/dwPLI attenua volume conduction ma scarta anche sincronia vera a lag zero;
- alcuni null danno coerenza immaginaria zero per costruzione: non usarli come prova forte lì.

### Generalizzabilità

Con connettoma template e parametri globali non prediciamo il singolo soggetto. Split-half misura stabilità/generalizzabilità di gruppo. La media di gruppo è tetto empirico/noise floor, non avversario da battere in senso ML.

Dopo fase scientifica, se serve simulatore più realistico, si può rifittare modello scelto usando anche connettività. Ma prima confronto pulito.

---

## 8. Controlli e ablazioni

Ogni ablazione va rifittata con stesso budget, salvo diagnosi meccanismo su soluzione già fittata.

Distinzione importante:

- ablazioni senza rifit: dicono da cosa dipende alpha in quella soluzione;
- ablazioni con rifit: dicono se ingrediente è necessario per spiegare i dati.

Null/controlli finali:

| Controllo | Spettro | Connettività immaginaria | Nota |
|---|---:|---:|---|
| \(G=0\), niente connessioni | sì | no | Per connettività può essere zero per costruzione |
| Connettoma surrogato/shuffleato | sì | sì | Preservare forza nodi, distribuzione pesi, relazione peso-distanza per quanto possibile |
| Connettoma geometrico \(W_{ij}=e^{-d_{ij}/\lambda}\) | sì | sì | Chiede se trattografia aggiunge oltre distanza |
| Ritardi rimescolati tra connessioni | secondario | sì | Testa mappa spaziale ritardi |
| Niente ritardi / ritardo uniforme | sì | solo se \(\gamma\ne0\) o non lineare | In omogeneo lineare simmetrico può dare zero per costruzione |
| Baseline lineare | sì | sì | Idealmente linearizzazione nodi o modello lineare su connettoma tipo Raj |
| Spin test / mappa postero-anteriore per \(\gamma\) | sì | sì | Null per gradiente |

Riportare sempre tetto/noise floor split-half per spettro e connettività.

Più seed e più surrogati: una singola simulazione/shuffle può vincere per caso.

Quando si mette \(G=0\) per diagnosi, compensare input medio che veniva dalla rete, altrimenti si sposta punto fisso e si confondono effetti.

---

## 9. Diagnosi origine alpha e meccanismo

Due domande distinte:

1. Dove nasce il ritmo: nodo locale o rete?
2. In che regime: risonanza rumorosa o ciclo limite?

Test da implementare:

- aumentare \(G\) da 0 al valore fittato seguendo modo dominante: se già vicino alpha a \(G=0\), locale; se ci arriva con accoppiamento, rete;
- moltiplicare ritardi per 0.5–1.5: se frequenza si sposta molto, ritardi contribuiscono;
- simulare rumore nullo da più condizioni iniziali: oscillazione persistente = ciclo limite; smorzata = risonanza;
- variare \(\sigma\): risonanza lineare scala in ampiezza con \(\sigma\); ciclo limite cambia meno;
- nodo singolo con parametri fittati: oscilla alpha da solo?
- \(G=0\) con compensazione input medio: alpha resta?
- niente ritardi: alpha resta?
- surrogato/geometrico: topografia e connettività peggiorano?
- Wilson–Cowan lento vs veloce: quale ipotesi è sostenuta?

Parameter recovery:

- generare dati sintetici da parametri noti;
- fittare con stessa pipeline;
- verificare recupero \(G\), drive, scala temporale, guadagno, fondo;
- model recovery incrociato: generare Wilson–Cowan, fittare Jansen–Rit e viceversa;
- se recovery fallisce, ridurre parametri o dichiarare non identificabilità prima di interpretare LEMON.

Identificabilità attesa fragile:

- \(G\) vs drive;
- guadagno vs \(\sigma\);
- scala temporale vs velocità conduzione;
- costanti sinaptiche interne;
- fondo rumore che assorbe potenza;
- \(G\) poco vincolato da solo spettro rende fragile predizione connettività: riportare intervallo predizioni compatibili col fit, non solo best fit.

---

## 10. Linearizzazione analitica e simulazioni non lineari

Pipeline consigliata:

- nodo singolo non lineare per biforcazioni, regimi, spettri simulati;
- rete linearizzata attorno a punto fisso stabile per fit rapido spettro/connettività;
- simulazioni non lineari come riferimento/controllo su casi selezionati.

Formula cross-spettro sensori in regime lineare:

\[
S_{\text{sensori}}(\omega)=L H(\omega) Q H(\omega)^\dagger L^\top + S_{\text{rumore osservazione}}
\]

dove \(H(\omega)\) è funzione di trasferimento rete con dinamica nodi, connettoma e ritardi come fattori \(e^{-i\omega\tau_{ij}}\); \(Q\) è covarianza rumore dinamico.

Vantaggi:

- niente lunghe simulazioni stocastiche per ogni fit;
- molti surrogati economici;
- GPU probabilmente non necessaria per baseline lineare.

Limiti:

- vale solo punto fisso stabile;
- non può scegliere ciclo limite;
- se soluzioni si accumulano sul confine stabilità, serve ramo simulato non lineare mirato;
- plasticità e dinamiche fortemente non lineari richiedono simulazioni vere.

Decisione da dichiarare nel README: fit principale in regime punto fisso linearizzato, con esplorazione non lineare nodo singolo e controlli selezionati; oppure doppio ramo lineare/non lineare se tempo e risultati lo richiedono.

---

## 11. Modifica principale: gradiente corticale

Gradiente corticale sensoriale-associativo: asse continuo lungo cui regioni cambiano proprietà. Estremo sensoriale/motorio: input esterni, risposte rapide/specifiche. Estremo associativo/default-mode: integrazione, scale temporali più lente, maggiore connessione corticale.

Ogni regione \(i\) ha posizione nota \(h_i\) sul gradiente, da atlante/letteratura. \(h_i\) non viene appreso.

Modifica primaria:

\[
\tau_i=\tau_0 e^{\gamma h_i}
\]

- \(\tau_0\): scala temporale media appresa;
- \(\gamma\): unico parametro aggiuntivo;
- \(\gamma=0\): baseline omogenea;
- ipotesi dichiarata prima: \(\gamma>0\), tempi più lunghi nelle aree associative, se \(h_i\) alto = associativo.

Null per \(\gamma\):

- mappa \(h_i\) permutata/spin test preservando autocorrelazione spaziale se possibile;
- mappa concorrente postero-anteriore, perché frequenza picco può variare lungo asse postero-anteriore non coincidente col sensoriale-associativo.

Alternative rimandate:

- target firing rate \(\rho_i=\rho_0 e^{\gamma h_i}\) con plasticità omeostatica locale: inibizione locale si adatta per mantenere attività vicino target. Rischio: a equilibrio equivale a peso inibitorio per regione e si confonde con drive negli spettri stazionari.
- classi discrete di regioni: più arbitrarie, più parametri, confronto secondario solo se tempo.

Non introdurre gradiente prima che baseline, recovery e null principali funzionino. Se professore si aspetta esplicitamente una modifica oltre al secondo nodo, mettere \(\gamma\) nel nucleo e ridurre Jansen–Rit a un fit principale senza analisi pari smorzamento.

---

## 12. Letteratura da citare e non reinventare

Da verificare in full text prima di citazione formale. Nomi emersi nelle discussioni/ricerche preliminari:

- Wilson & Cowan 1972: modello E/I originale.
- Jansen & Rit 1995: colonna corticale/EEG alpha.
- Abeysuriya et al. 2018: Wilson–Cowan whole-brain, ritardi, rumore, plasticità inibitoria, MEG functional connectivity.
- Griffiths et al. 2020: modello cortico-talamico Wilson–Cowan, 68 nodi, M/EEG spectra/functional connectivity. Ricorda limite: alpha può avere origine talamocorticale assente nel nostro modello solo corticale.
- Demirtas et al. 2019: eterogeneità gerarchica regionale, gradiente, fit out-of-sample.
- Raj et al.: modello lineare/spectral graph su connettoma per spettri MEG; baseline forte.
- Hartoyo et al. 2019: identificabilità parametri da spettri alpha; pochi parametri identificabili.
- Xie et al.: Wilson–Cowan con connettoma, identificabilità, connettoma non necessariamente migliora fit spettri EEG.
- Forrester et al. 2020: dinamica nodo Jansen–Rit e rapporto struttura-funzione.
- Castaldo et al. 2023: Wilson–Cowan vs Stuart-Landau, MEG/fMRI, ritardi importanti.
- Bastiaens et al. 2025: confronto modelli alpha incluso Jansen–Rit e cortico-talamico.
- Coronel-Oliveros et al. 2026: Jansen–Rit multi-frequenza con plasticità inibitoria omeostatica, EEG/fMRI.
- LEMON dataset paper: Babayan et al. 2019.

Non dichiarare assenza letteratura da ricerche non sistematiche. Formulazione sicura: “nelle ricerche preliminari non abbiamo trovato questo confronto esatto in questa forma; i pezzi esistono quasi tutti”.

---

## 13. Architettura codice consigliata

Struttura suggerita, adattabile al repo esistente:

```text
project/
  README.md
  configs/
    base.yaml
    wc.yaml
    jr.yaml
    nulls.yaml
  data/
    raw/              # non versionare dati pesanti
    processed/
    external/         # atlante, connettoma, leadfield, gradiente
  src/
    anatomy.py        # atlante, connettoma, distanze, leadfield, gradiente
    nodes.py          # Wilson-Cowan, Jansen-Rit, linearizzazioni
    simulate.py       # simulazioni non lineari con ritardi
    linear_spectra.py # cross-spettro analitico
    observation.py    # leadfield, riferimento, guadagno, fondo
    features.py       # PSD, log-PSD, coerenza immaginaria, dwPLI
    lemon.py          # loader/preprocessing LEMON
    fitting.py        # loss, ottimizzazione, split-half, recovery
    nulls.py          # surrogati, geometrico, ritardi rimescolati, spin test
    diagnostics.py    # Hopf/smorzamento, origine alpha, sensibilità
    plots.py
  scripts/
    01_single_node.py
    02_extract_lemon_features.py
    03_fit_baseline.py
    04_nulls.py
    05_gradient.py
    06_make_figures.py
  tests/
    test_nodes.py
    test_observation.py
    test_features.py
    test_linear_vs_simulated.py
  results/
    runs/
    figures/
    tables/
```

Regole codice:

- config esplicite, niente parametri magici nascosti;
- seed salvato in ogni run;
- salvare config, git commit se disponibile, metriche, parametri, regime/smorzamento;
- funzioni pure per feature: stessa funzione per EEG reale e simulato;
- test su dati sintetici prima di LEMON;
- confronto lineare vs simulato su casi stabili;
- niente loop Python nodo-per-nodo nelle simulazioni principali se evitabile; vettorizzare NumPy/PyTorch/JAX;
- ritardi con buffer circolare o interpolazione dichiarata;
- unità di misura dichiarate: secondi/ms, Hz, microvolt o unità arbitrarie;
- figure riproducibili da script.

---

## 14. Piano di lavoro incrementale

### Milestone 0 — Setup e decisioni

- scegliere atlante/connettoma/leadfield/gradiente disponibili;
- verificare canali LEMON e riferimento;
- fissare equazioni Wilson–Cowan/Jansen–Rit e parametri standard;
- scrivere config base;
- test sintetici minimi.

Output: README decisioni, loader anatomia, test che passano.

### Milestone 1 — Nodo singolo

- simulare Wilson–Cowan e Jansen–Rit isolati;
- mappe input/scala temporale;
- biforcazioni/regimi;
- spettri lineari vs simulati;
- smorzamento relativo;
- identificare range lento/veloce Wilson–Cowan.

Output: figure nodo singolo, tabella regimi, range parametrici giustificati.

### Milestone 2 — Rete e osservazione sintetica

- rete 68 regioni con connettoma template;
- ritardi da distanza;
- leadfield e riferimento;
- EEG simulato;
- feature log-PSD e connettività;
- confronto cross-spettro analitico vs simulazione non lineare in regime stabile.

Output: pipeline sintetica end-to-end.

### Milestone 3 — Feature LEMON

- download/preprocessing LEMON giovani occhi chiusi;
- selezione canali/epoche;
- riferimento coerente col modello;
- log-PSD per soggetto/canale;
- connettività per soggetto/gruppo;
- riproducibilità split-half spettro e connettività;
- noise floor/tetto split-half.

Output: dataset feature pulito, report qualità, metriche riproducibilità.

### Milestone 4 — Fit baseline

- fit split-half Wilson–Cowan e Jansen–Rit su log-PSD;
- parametri: \(G\), drive, scala temporale, guadagno, fondo piatto;
- regime libero ma riportato smorzamento;
- validazione connettività held-out;
- intervallo predizioni compatibili, non solo best fit;
- parameter recovery e model recovery incrociato sui modelli base.

Output: tabella fit, figure spettri reali vs simulati, connettività predetta vs reale, diagnosi regime.

### Milestone 5 — Null/ablazioni

- \(G=0\) per spettro;
- connettoma surrogato;
- connettoma geometrico;
- ritardi rimescolati;
- niente ritardi/ritardo uniforme dove informativo;
- baseline lineare;
- più seed/surrogati;
- ogni null rifittato stesso budget.

Output: tabella null spettro/connettività, conclusione su anatomia/ritardi.

### Milestone 6 — Diagnosi meccanismo alpha

- \(G\) da 0 a fit seguendo modo dominante;
- scala ritardi 0.5–1.5;
- rumore zero;
- variazione \(\sigma\);
- Wilson–Cowan lento vs veloce;
- ablazioni senza rifit per meccanismo, con rifit per necessità.

Output: classificazione origine alpha e regime per ciascun modello.

### Milestone 7 — Gradiente corticale

Solo se baseline/recovery/null reggono:

- \(\tau_i=\tau_0 e^{\gamma h_i}\);
- fit \(\gamma\) con ipotesi segno dichiarata;
- null spin/permutazione e mappa postero-anteriore;
- validazione connettività held-out;
- confronto \(\gamma=0\).

Output: effetto \(\gamma\), incertezza, null, interpretazione.

### Milestone 8 — Figure e relazione

Figure minime:

1. schema modello: regioni → connettoma/ritardi → leadfield → EEG;
2. nodo singolo: regimi/spettri WC vs JR;
3. spettro reale vs simulato;
4. connettività reale vs predetta;
5. null/ablazioni;
6. diagnosi alpha/regime;
7. gradiente \(\gamma\) se fatto.

Relazione: domanda, letteratura, metodi, controlli, risultati, limiti. Dichiarare che modello solo corticale non distingue origine talamocorticale alpha.

---

## 15. Criteri di accettazione

Il progetto è in buono stato se:

- pipeline sintetica riproduce feature note;
- linearizzato e simulato concordano in regime stabile entro tolleranza dichiarata;
- parameter recovery mostra quali parametri sono recuperabili e quali no;
- fit LEMON split-half è stabile;
- connettività held-out è riproducibile nei dati reali prima di usarla come validazione;
- null principali sono rifittati;
- regime/smorzamento riportati per ogni fit;
- conclusioni non superano controlli: niente claim anatomia se surrogato/geometrico pareggiano; niente claim nodo se recovery incrociato fallisce; niente claim gradiente se spin test pareggia.

Se tempo poco, versione minima:

1. nodo singolo WC/JR;
2. rete 68 regioni;
3. fit split-half spettro con \(G\), drive, scala temporale, guadagno, fondo;
4. una metrica connettività held-out se riproducibile;
5. null \(G=0\), surrogato, geometrico;
6. parameter recovery e diagnosi meccanismo;
7. \(\gamma\) solo dopo.

---

## 16. Rischi principali

- Alpha gratis in Jansen–Rit e scala temporale Wilson–Cowan arbitraria: mitigare con scala temporale libera entrambi e range dichiarati.
- Parametri non confrontabili: usare ruoli, smorzamento, frequenza dominante, accoppiamento effettivo.
- Nodi identici: topografia può nascere solo da connettoma/leadfield; alpha posteriore può fallire in entrambi senza dire molto sul nodo. Gradiente \(\gamma\) è estensione mirata.
- Soluzione non unica: riportare regioni parametriche compatibili e intervallo predizioni.
- Fondo rumore assorbe tutto: riportare potenza spiegata da fondo.
- Volume conduction: usare connettività immaginaria/dwPLI con cautela e null corretti.
- Leadfield template sbagliato: sensibilità a perturbazioni se tempo.
- LEMON alpha dominante occhi chiusi: dichiarare che domanda è su EEG riposo occhi chiusi, non EEG generale.
- Origine talamocorticale alpha non distinguibile con modello solo corticale.
- Overfitting scientifico: troppe feature/assi. Tenere metrica primaria e tagli dichiarati.

---

## 17. Messaggio al professore, versione corrente

Buongiorno,  
leggendo la letteratura ho scoperto i whole-brain model, che cercano di riprodurre approssimativamente l’attività dell’intero cervello dividendo la corteccia in regioni, rappresentandole con nodi neural mass model (Wilson-Cowan, Jansen-Rit, ecc.), collegati tramite un connettoma strutturale template e proiettando l’attività simulata su un leadfield approssimato per ottenere un EEG simulato da confrontare statisticamente con EEG reali.

L’idea è vedere quali valori di pochi parametri globali, per esempio forza delle connessioni, input medio e scala temporale del nodo, guadagno e fondo di rumore nel modello di osservazione, permettono di ottenere statistiche comparabili, fissando gli altri a valori standard di letteratura. Una cosa simile è stata fatta con Jansen-Rit; io vorrei partire da Wilson-Cowan e confrontare i due nodi nella stessa pipeline.

Prima studierei il nodo singolo, per separare dinamica locale, regime dinamico ed effetto della rete. Poi fitterei il modello whole-brain sullo spettro EEG per canale e userei la connettività tra canali come validazione non fittata. Dopo la baseline farei ablazioni rifittate per esempio niente connessioni, connettoma surrogato o geometrico, ritardi rimossi o rimescolati; per capire quali componenti sono davvero essenziali.

Se il modello regge, proverei una modifica di eterogeneità basata sul gradiente corticale sensoriale-associativo: un solo parametro aggiuntivo controlla quanto la posizione di ogni regione sul gradiente modifica la scala temporale del nodo.

So che Wilson-Cowan e Jansen-Rit whole-brain esistono già in letteratura; qui l’interesse sarebbe il confronto diretto nella stessa pipeline, io utilizzerei un connettoma template invece che specifico per paziente e target EEG reali, per capire quali vincoli parametrici servono, in che regime dinamico finiscono i due modelli, e quanto contano i vincoli anatomici. Cercando di capire le distinzioni tra i tipi di nodi.

Le sembra una direzione sensata per il progetto d’esame, o preferirebbe configurazioni multi-popolazione più semplici?

Grazie,  
Pietro

Nota interna: nel messaggio Pietro non ha voluto specificare LEMON perché ritiene che al professore non interessi in questa fase. Nel codice/piano LEMON resta dataset principale candidato.

---

## 18. Prime azioni richieste a Claude Code

1. Leggere questo brief e riassumere in 10 righe cosa hai capito, cosa è fissato e cosa è ancora da decidere.
2. Proporre struttura repo minima e dipendenze Python.
3. Implementare nodo singolo Wilson–Cowan e Jansen–Rit con test.
4. Implementare linearizzazione e spettro nodo singolo; confrontare con simulazione.
5. Solo dopo, anatomia template e rete.
6. Non scaricare dati pesanti senza confermare percorso, spazio e subset.
7. Non introdurre plasticità/classi/TUAB/risoluzioni multiple senza richiesta esplicita di Pietro.
