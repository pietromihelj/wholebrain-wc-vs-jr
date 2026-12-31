# Memoria teorica

**Ultimo aggiornamento:** 2026-12-31

> Sapere stabile: fondamenta + storico dei ragionamenti, risultati e loro significato,
> il *perché* delle direzioni prese. Cresce nel tempo, senza doppioni.
> Il brief completo è in `brief-claude-code-whole-brain-wc-jr.md` (radice repo): qui solo l'essenziale e le decisioni prese.

## Fondamenta (immutabile)
- **Genesi del progetto:** progetto d'esame magistrale di Computational Neuroscience (prof. D'Onofrio), studente Pietro Mihelj. A lezione visti modelli a 1–2 popolazioni (Wilson–Cowan). Il prof ha approvato in linea di principio un progetto multi-popolazione, chiedendo controllo letteratura. Separato dal progetto hvEEGNet (prof.ssa Cisotto): non mescolare.
- **Obiettivi:** domanda scientifica = quali proprietà dell'EEG a riposo richiedono la specifica rete anatomica, e la risposta cambia tra Wilson–Cowan (WC) e Jansen–Rit (JR)? Modello whole-brain ~68 regioni, connettoma template, ritardi da distanza, leadfield approssimato; stessa pipeline per i due nodi. Non è un digital twin individuale. Risultato negativo accettabile se controlli puliti. Non spacciare WC/JR whole-brain per novità: il contributo è il benchmark controllato.
- **KPI / criteri di accettazione:** pipeline sintetica riproduce feature note; lineare e simulato concordano in regime stabile; parameter/model recovery dichiarano cosa è identificabile; fit LEMON split-half stabile; connettività held-out riproducibile nei dati prima di usarla; null rifittati; regime/smorzamento riportati per ogni fit; nessun claim oltre i controlli (anatomia, nodo, gradiente).
- **Stato di partenza (2026-12-23):** solo il brief e la repo; nessun codice. Dati: solo LEMON (nessun altro EEG).

## Decisioni di impianto (dal brief, §2–§11)
- Fit su log-spettro per canale ~2–30 Hz; ~5 parametri liberi: G, drive, scala temporale, guadagno globale, fondo piatto. Connettività (coerenza immaginaria o dwPLI) = validazione non fittata.
- Tre categorie da non confondere in nomi/config/figure: vincoli anatomici (atlante, connettoma, ritardi, leadfield), vincoli dinamici (G, drive, scala temporale, regime), modello di osservazione (leadfield + variabile EEG + guadagno + fondo + riferimento).
- Fit principale in regime lineare (punto fisso); simulazioni non lineari solo su casi selezionati.
- Tagli decisi: niente TUAB, multi-risoluzione, classi di regioni, plasticità hebbiana, specparam come target, fit individuale come predizione.
- Modifica principale solo dopo baseline: gradiente corticale τᵢ = τ₀·e^(γhᵢ) (un solo parametro γ).

## Storico ragionamenti e risultati
### 2026-12-23 — Dati: solo LEMON, ispezione del dataset NEMAR nm000179
- Decisione di Pietro: gli EEG generici che aveva sul PC sono stati eliminati; si usa solo LEMON (sintetici per i test del codice).
- Il dataset NEMAR ha solo il **raw** BrainVision (.vhdr/.eeg/.vmrk), non il preprocessato: serve preprocessing nostro (MNE). Scelta ritenuta giusta: il brief vuole controllo su filtro, canali cattivi e riferimento coerente col modello.
- 215 soggetti, ~633 MB ciascuno, ~136 GB totali; ogni file contiene alternati EO ed EC (~60 s), quindi non si può scaricare solo EC. 5 soggetti assenti (sub-010235, -237, -259, -281, -293).
- 2500 Hz, 1022 s, riferimento online FCz (FCz non è tra i canali), 61 EEG (incluso AFz, che la README dà come massa: da verificare) + VEOG = 62. Marker: S210 = occhi chiusi, S200 = occhi aperti.
- `participants.tsv` NEMAR ha età/sesso **tutti n/a**: gruppo giovane/anziano non identificabile da lì. Fonte alternativa: `META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv` sul server originale MPI (ftp.gwdg.de, 39 KB). Da scaricare e incrociare con gli ID.
- Contenuto del dataset (README NEMAR): giovani 20–35 anni N=153, anziani 59–77 N=74 (conteggi della README originale; il dataset ha 215 soggetti).
- `.github/` e `.nemar/` dentro il clone sono infrastruttura NEMAR (workflow di validazione/DOI, metadati): irrilevanti per il progetto. `.nemar/availability-report.json` conferma 430 file (215 × .eeg + .vhdr) e 136,28 GB, dataset completo.

### 2026-12-23 — Selezione soggetti e struttura dei file LEMON
- Età dal CSV originale MPI (a fasce di 5 anni): 20–35 anni = 152 soggetti nel CSV; di questi **143 sono presenti in NEMAR** → lista in `configs/lemon_subjects_young.txt` (92,3 GB). 1 soggetto 35–40 e i 55–80 anni (anziani) esclusi. 12 ID del CSV non sono in NEMAR (5 non registrati + 7 altri).
- Scelta: scaricare solo i giovani (coerente col brief; gli anziani introdurrebbero un confondente di età con un connettoma template giovane). Il soggetto di prova sub-010002 è 65–70 anni → non fa parte del campione.
- Struttura registrazione (verificata su un file): 16 blocchi alternati, **EC per primo** (S210 da ~6 s), ognuno ~58–60 s; i marker S210/S200 si ripetono ogni 2 s dentro il blocco (30 per blocco, 240 per condizione), NON solo all'onset come dice la README. EC totale ≈ 8 blocchi ≈ 8 min. Altri marker: "S 1" (17, significato non noto), un Comment a t=0.
- Il dato NEMAR è il raw originale MPI ri-scritto in BrainVision float32 da `convert_lemon.py` (EEGDash); unica modifica: VEOG ritipizzato EOG. I campi di sidecar (ground AFz, 50 Hz, ecc.) sono testo fisso dello script, non misure per soggetto. AFz risulta comunque tra i canali dati: da chiarire.
- Layout finale dati (non versionato): `data/raw/lemon/{README.md, dataset_description.json, META_File_IDs_...csv, sub-XXXXXX/eeg/*}` solo giovani; niente clone git-annex.

### 2026-12-23 — Verifica fonti anatomiche (da documentazione, nulla installato)
- **ENIGMA `load_sc()`**: SIFT2, matrice di gruppo **log-trasformata** e **sparsificata** con soglia dipendente dalla distanza (preserva la distribuzione delle lunghezze); NON sono conteggi grezzi né densi. Nessuna matrice di lunghezze. Richiede **Python 3.10 + VTK 9.3.1** (BSD-3) → env conda dedicato, esportare una volta la matrice in `data/external/` e non portarsi dietro la dipendenza. Nessun loader di gradiente trovato.
- **Margulies 2016** su neuromaps: `('margulies2016','fcgradient01','fsLR','32k')`; trasformazione `fslr_to_fsaverage`; parcellazione con `Parcellater` (DK via `annot_to_gifti` sui `.annot` di `aparc`, passaggio dedotto, non documentato). neuromaps richiede Connectome Workbench (`wb_command`). Null parcellati: `alexander_bloch` (con `parcellation=`), `vasa`, `hungarian`, `baum`, `cornblath` (documentazione incoerente).
- **ENIGMA `spin_test(map1, map2, surface_name='fsa5', parcellation_name='aparc', type, n_rot, null_dist)`** testa la correlazione tra due mappe; per il fit di γ servono le mappe h ruotate → `rotate_parcellation` o i null di neuromaps.
- **MNE**: `fetch_fsaverage()` → BEM 3 strati + `fsaverage-ico-5-src.fif` (20484 vertici) + trans. Il tutorial usa il montaggio **`fsaverage_1005`** (non `standard_1005`: correggo la proposta precedente). Orientazione fissa richiede `convert_forward_solution(..., surf_ori=True, force_fixed=True)` (non nel tutorial, da conoscenza mia: da provare). Etichette DK: 68 o 70? e copertura canali LEMON (PO9, PO10, AF7…) da verificare all'installazione.
- **Connettomi con lunghezze di fibra (non confermati)**: tvb-data (Zenodo 10128131, 337 MB: default connectivity non confermata come DK-68); Rosen & Halgren 2021 (pagina eNeuro 403, non letta); consensus Betzel 2019 (metodo, non dati).

### 2026-12-23 — Ambienti Python e torch (RTX 5080)
- Sistema: Fedora 44, kernel 7.2, driver NVIDIA 615.71 (CUDA 13.4), conda 25.11 (canale solo conda-forge), Python di sistema 3.14.
- `ml_env` (altro progetto, NON toccare): Python 3.11, torch **2.13.0+cu130** (pip) con `torch.cuda.is_available()=True` e arch list con `sm_120` → è la build che funziona sulla 5080. Se serve torch qui: riprodurre esattamente questa versione e verificare arch list + `is_available()`; non usare altri wheel.
- Scelta: due ambienti. `wholebrain` (py 3.11, senza torch: il baseline lineare non usa GPU) e `export_tmp` usa-e-getta (py 3.10 + vtk 9.3.1 + enigmatoolbox + brainspace) per esportare dati anatomici in `.npy/.csv` in `data/external/`, poi si elimina (stessa logica per altre conversioni future). `wholebrain` include `torch==2.13.0+cu130` (indice PyTorch cu130 verificato: wheel cp311 x86_64 presente). File in `envs/`.

### 2026-12-23 — Piano per il connettoma ENIGMA (da eseguire quando sarà esportato)
1. Esportare in `export_tmp`: matrice 68×68 + etichette in ordine, in `.npy/.csv` (non versionati).
2. Ispezionare: base del log, valori minimi, significato degli zeri (assenza vs log(1)=0), sparsità, connessione del grafo, simmetria, asimmetrie emisferiche.
3. Decidere la scala del peso (valori così come sono o riportati in lineare) con la distribuzione davanti; dichiararlo nel README.
4. Simmetrizzare, diagonale a 0, normalizzare (forza media in ingresso; sensibilità riga e raggio spettrale).
5. Distanze: centroidi DK su `fsaverage` (MNE) → `τᵢⱼ = Dᵢⱼ/v`.
6. Costruire i null (rimescolato con forza dei nodi preservata, geometrico `exp(-d/λ)`).
7. Non fidarsi dell'ordine delle regioni: allineare SEMPRE per nome ai label DK di `fsaverage` (leadfield) e al gradiente.

### 2026-12-23 — Gradiente: fsaverage vs fsLR (verifica doc, non installato)
- Nessuna mappa Margulies su fsaverage trovata (NeuroVault: mappe volumetriche; neuromaps: solo fsLR 32k). BrainSpace ha `load_gradient(name, idx, join)` "for conte69" (Conte69 ≈ fsLR 32k, dalla doc BrainSpace; nomi accettati non verificati).
- Idea: il gradiente serve come 68 numeri per regione DK → si può parcellarlo **direttamente in fsLR** se si hanno le etichette DK su fsLR/conte69 (un thread ENIGMA dice che l'ordine delle parcelle è lo stesso su fsa5 e Conte69), senza ricampionare e senza `wb_command`. Nessun file DK-su-fsLR già pronto trovato. Da verificare in `export_tmp`.

### 2026-12-23 — Matrice ENIGMA ispezionata (esportata in `data/external/enigma/{sc_ctx.npy, sc_ctx_labels.txt}`, non versionati)
- 68×68 float64, **simmetrica**, diagonale 0, ordine = 34 regioni `L_*` poi 34 `R_*` (alfabetico DK, `L_insula` ultima per emisfero; nomi tipo `L_bankssts`, da mappare a `bankssts-lh` di MNE). Grafo connesso (68/68), nessun nodo isolato; grado min/mediana/max 4/20/41; forza (somma pesi) 34/141/330; autovalore massimo 173,5.
- **Sparsa**: 30,6% delle coppie non nulle (45% intra-emisferico, 17% inter-emisferico). Connessioni omotopiche (stessa regione L–R): solo **22 su 34** non nulle → accoppiamento interemisferico probabilmente sottostimato (soglia + tractografia); da dichiarare come limite.
- Valori non nulli in [1,24; 12,6], mediana 7,5; nessun valore ≤1 → gli zeri sono archi assenti, non log(1). Compatibili con log naturale di pesi SIFT2 (log10 darebbe ~4·10¹² streamline, più dei 40 milioni totali); la base esatta NON è dimostrata. Non sono interi (pesi SIFT2 frazionari).
- Conseguenza: il range è compresso (rapporto ~10 tra arco più debole e più forte in scala log, ~10⁵ in lineare). Scegliere con sensibilità: (A) valori così come sono [baseline proposta], (B) esponenziale (lineare; dipende dalla base), (C) binaria (solo pattern), eventualmente (D) rango.
- Normalizzazione: dividere per la forza media in ingresso porta il raggio spettrale a ~1,14 (autovalore 173,5 vs forza media 151,8; la mediana e' 141): G ha un significato leggibile.

### 2026-12-23 — Letteratura sul connettoma ENIGMA e scelta del peso
- Dal paper ENIGMA (Larivière et al. 2021, Nat Methods; letto solo in parte via bioRxiv, Methods non verbatim) e dalla doc: 207 adulti sani HCP, MRtrix3, 40 milioni di streamline iniziali, FA cutoff 0,06, SIFT2, DK 68 corticali + 14 sottocorticali; matrice di gruppo con soglia dipendente dalla distanza (ref. [103], presumibilmente Betzel et al. 2019, Network Neuroscience 3(2):475, non nominata nel testo letto) e poi "log transformed to reduce connectivity strength variance". **Base del log, offset e ordine log/soglia: non dichiarati.** Betzel 2019: la soglia uniforme sovra-rappresenta le connessioni corte; quella dipendente dalla distanza preserva la distribuzione delle lunghezze.
- **Decisione di Pietro: baseline = valori della matrice così come sono (opzione A).** La base conta solo se si esponenzia (opzione B): lì assumere ln e dichiararlo. C (binaria) come controllo.
- Connessioni omotopiche **assenti** (12/34): bankssts, fusiform, inferiorparietal, lateraloccipital, middletemporal, parsopercularis, parsorbitalis, parstriangularis, superiortemporal, supramarginal, transversetemporal, insula (cortecce laterali). Presenti e forti: superiorfrontal (12,6), paracentral, superiorparietal, rostralmiddlefrontal, precentral, precuneus. Rilevante per la sincronia posteriore interemisferica (lateraloccipital!). Possibile sensibilità futura: aggiungere le coppie omotopiche mancanti.
- Allineamento regioni: sempre **per nome**. ENIGMA ha ordine `L_*` poi `R_*` con `insula` ultima; MNE (`sort=True`) ordina per nome, quindi `-lh/-rh` risultano alternati. Mappare con `L_x`→`x-lh`, `R_x`→`x-rh` e verificare che i 68 nomi coincidano.

### 2026-12-24 — Leadfield, distanze, gradiente: costruiti e verificati
- **Velocità di conduzione v** (parametro tunabile, non appreso). Letteratura: Lemaréchal et al. 2022 (Brain, atlante dei ritardi da CCEP, 780 pazienti): velocità cortico-corticale mediana ~3,9 m/s, ritardo mediano ~10,2 ms, solo 16% >20 ms; <15 anni ritardi maggiori (adulti = giovani adulti: valore applicabile); stima indiretta. Un modello su tractografia riporta mediana 26 m/s (fonte non verificata). Valore di Abeysuriya 2018 non verificato. Con le nostre distanze (centroidi, white): archi presenti hanno ritardo mediano 12,9 ms a 3,9 m/s e 10,1 ms a 5 m/s ≈ mediana CCEP. **Proposta baseline v = 5 m/s, sensibilità 3–10 m/s** **CONFERMATO da Pietro (2026-12-24): v = 5 m/s baseline, sensibilità 3–10.** Limite noto: distanze in linea retta tra centroidi, le fibre reali sono più lunghe (ipotesi non verificata: v=5 retta ~ v più bassa sul percorso vero).
- **MNE `fsaverage`** (scaricato in `~/mne_data`, 762 MB): `read_labels_from_annot` dà 69 label (68 + `unknown-lh`); tutti i 68 nomi ENIGMA trovati con `L_x→x-lh`; i 61 canali LEMON sono tutti in `fsaverage_1005`; i canali sono identici in tutti i soggetti. Leadfield regionale (61×68): dipoli normali, orientazione fissa, average reference, media per regione (17–763 vertici, mediana 224). Controlli: somma colonne ~0, rango 60, topografie plausibili (lateraloccipital→PO7/O1; precentral→C3/FC3; L e R speculari). Pericalcarine L–R: corr −0,77 (normali opposte sulle pareti mediali → a parità di segno i campi si cancellano sulla linea mediana; fisica reale, da ricordare nell'interpretazione del segno di x_i).
- **Distanze** tra centroidi (media vertici sulla white, mm): 12–153, mediana 76; archi presenti 53 mm di media vs 85 mm degli assenti; corr(peso, distanza) = −0,43 sugli archi presenti (attesa: i pesi decadono con la distanza).
- **Ordine ENIGMA**: è l'ordine degli id FreeSurfer (alfabetico fino a supramarginal, poi frontalpole, temporalpole, transversetemporal, insula) senza corpuscallosum; NON alfabetico puro. `aparc_conte69.csv` ha id 0–70 (35 per emisfero compreso corpuscallosum: id 4 e 39): per mappare ai 68 nomi escludere 4 e 39 (un primo tentativo senza esclusione dava corr L–R 0,06; con l'esclusione 0,988).
- **Gradiente h**: nessun Workbench necessario. `brainspace.datasets.load_gradient('fc', idx=0, join=True)` (conte69 = fsLR 32k; dati HCP di Vos de Wael et al. 2018, **non** la mappa originale di Margulies 2016 anche se stesso metodo: da dichiarare) parcellato con `aparc_conte69.csv` di ENIGMA → `data/external/enigma/gradient_fc1_dk68.csv`. Estremo basso: postcentral, precentral, paracentral, cuneus, pericalcarine, lateraloccipital; alto: middletemporal, inferiorparietal, rostralmiddlefrontal, frontalpole, medialorbitofrontal (asse sensorimotorio→associativo, alto = associativo: coerente con l'ipotesi γ>0). Alternativa concorrente già su DK in ENIGMA: `histology/bb_gradient_aparc.csv` (gradiente BigBrain). Opzionale: confronto con la mappa Margulies di neuromaps (fsLR 32k) parcellata con lo stesso `aparc_conte69`.

### 2026-12-24 Normalizzazione del connettoma (decisa)
Scala fissa per dare significato a G (senza, C*10 e G/10 sono lo stesso modello; surrogati e controlli vanno riscalati col metodo stesso). Si usano due scale equivalenti a meno di una costante: A = forza media in ingresso (151,81), B = raggio spettrale (173,54); rapporto 1,143. Fit con A, G riportato anche in B. Riga-per-riga scartata: cancella la differenza tra nodi centrali e periferici, che e' parte dell'anatomia testata.

### 2026-12-24 QC LEMON (sub-010003) - fatti verificati
- Blocchi: 8 EC + 8 EO da 60 s, EC per primo, ~480 s per condizione, durata 1007,9 s, 61 canali EEG + VEOG, riferimento FCz (non presente tra i canali: potenziali relativi a FCz).
- Nel `.vmrk` i codici sono RINUMERATI (S210 -> 'S  4', S200 -> 'S  3', gli "S 1" originali -> 'S  2', il commento a t=0 -> 'S  1'): usare sempre `events.tsv`, non le annotazioni lette da MNE.
- Alfa posteriore EC/EO: picco 10,0 Hz, rapporto potenza 7,2 (effetto Berger presente); EO ha picco debole. Nessuna rete a 50 Hz evidente. Ampiezza mediana 8,9 uV (1-40 Hz). ~5% epoche da 2 s con picco-picco >150 uV (blink).
- Canale T7 con rumore ad alta frequenza (60-95 Hz, z=3,3): candidato da escludere/interpolare.
- AFz: registrato come canale normale (std e correlazione coi vicini 0,97). Il README dice "ground = AFz (inferred)": probabilmente sbagliato; un riassunto (NON verificato verbatim) della pagina Babayan 2019 dice riferimento FCz e massa allo sterno.
- Riferimento medio: leadfield e dati usano la media sui 61 canali (FCz escluso): coerente tra modello e dati, lieve differenza dalla media a 62 con FCz=0 (da dichiarare).

### 2026-12-24 Nodi singoli (Milestone 1) - decisioni e risultati
- Equazioni/convenzioni in `src/nodes.py`. Tempo in s; `time_scale` k: deriva*k (frequenze*k, smorzamento e punto fisso invariati). Rumore additivo bianco: WC su E, JR su p (x A*a). Osservata: WC E, JR y1-y2. Integratore: Heun stocastico (Euler-Maruyama aggiunge smorzamento negativo ~omega^2 dt/2 e destabilizza i modi con smorzamento <~0,01: trovato e corretto).
- WC: set a ciclo limite di Wilson-Cowan 1972 (provenienza non verificata sul testo originale) MA c_ee=12 invece di 16: con 16 non esiste fuoco stabile vicino a Hopf. tau_E=tau_I=10 ms, drive P. Regimi: P<1,3 nodo silente; 1,3-4,9 fuoco stabile poco smorzato (smorzamento ~0,01, f(k=1) 23-70 Hz); Hopf a P=4,97; 5-6,8 ciclo limite; 6,9 bistabile; >=7 nodo stabile.
- JR (A=3,25 B=22 a=100 b=50 C=135 e0=2,5 v0=6 r=0,56): Hopf a p=89,8 (10,4 Hz) e p=315,7 (11,2 Hz); ciclo limite alfa (~11 Hz, ampiezza ~3 mV picco-picco a p=220) in mezzo; p<~90 bistabile; p>316 fuoco stabile (smorzamento 0,003 a 316, 0,08 a 500, 0,33 a 700). JR ha alfa ~10-11 Hz con costanti standard (k~0,9).
- WC per avere alfa locale (10 Hz) serve k=0,14-0,43 (tau_eff 23-70 ms, cioe' 2-7 volte le costanti standard); WC "veloce": k~1 da' 40-70 Hz (gamma) -> alfa dovrebbe emergere da rete/ritardi. Range lento/veloce in `results/nodo_singolo/tabelle/nodo_scala_temporale.csv`. Eccezione (2026-12-27): quel range vale per P >= 1,5; vicino all'inizio del regime oscillante (P 1,3) WC arriva a ~10 Hz anche con k ~1,3, con picco largo (smorzamento 0,38).
- Spettro lineare (formula analitica) vs simulazione non lineare: correlazione log-PSD 2-30 Hz >=0,998 in 6 casi (smorzamento 0,01-0,38), picchi uguali entro 0,25 Hz, con rumore piccolo (std osservata 1e-3 per WC, 0,03 mV per JR). Con rumore grande vicino a Hopf il lineare smette di valere (dato da ricordare per il fit).

### 2026-12-24 Rete, spettri lineari, fit: scelte di impianto e VERIFICHE DEL CODICE
> REGOLA (Pietro, 2026-12-26): i dati sintetici servono SOLO a controllare che il codice giri. Nessuna conclusione scientifica da run/test sintetici su rete, fit, null o connettivita' (confonderebbe l'esperimento vero). Le uniche conclusioni valide da simulazione sono quelle del NODO SINGOLO (Milestone 1), dove il modello e' l'oggetto di studio.
- **Accoppiamento** (`src/network.py`): `inp_i = G * sum_j Cn_ij * out_j(t - D_ij/v)`. WC: out = E, entra sommato al drive P dentro la sigmoide di E. JR: out = S(y1-y2) (scarica piramidale, max 2*e0 = 5/s), entra sommato a p (eq. di y4, x A*a). G NON e' confrontabile tra WC e JR (unita' diverse): si confrontano ruoli/smorzamento (brief 5.3). Scelta mia, da confermare con Pietro (alternative: JR con rate scalato, WC con E-I).
- **Punto fisso di rete**: con accoppiamento ogni regione riceve un input diverso (forza in ingresso diversa) quindi ha un punto fisso diverso: non e' un artefatto. Trovato con Newton + continuazione in G dal nodo isolato (ramo "lowest" tra i punti fisso stabili).
- **Cross-spettro lineare con ritardi** (`src/linear_spectra.py`): formula di Woodbury, `Hx = diag(h) + diag(rho)(I - G K diag(gamma))^-1 G K diag(kappa)`, solo sistemi n x n. Verificato = inversione piena (rtol 1e-6) per WC e JR, e G=0 = `linear_psd` del nodo. **Lineare vs simulazione non lineare con ritardi** (rete 6 regioni, 90-120 s): correlazione log-PSD >0,98 nei test; 0,998/0,997 (WC/JR) nella pipeline sintetica.
- **Stabilita' con ritardi** (`diagnostics.nyquist_unstable_count`): i ritardi possono destabilizzare, quindi gli autovalori a ritardo nullo non bastano. Equazione caratteristica = det(sI-J_blk) * det(I - G K(s) diag(gamma(s))); se i blocchi locali sono stabili le radici instabili = giri della fase di F(iw)=det(I-G K gamma) (principio dell'argomento, griglia adattiva + coda analitica oltre la frequenza di taglio). Verificato contro gli autovalori a ritardo nullo (WC e JR). LIMITE: radici con |Re s| << 2*pi*df sfuggono (a 0,14/s persa con df=0,5 Hz, trovata con 0,1 Hz): sul bordo di Hopf la verifica finale e' la simulazione. Criterio conservativo: se un blocco locale e' instabile dichiara instabile.
- **Guadagno = sigma**: in regime lineare la simulazione con rumore sigma_sim fittata con sigma=1 restituisce gain = sigma_sim (0,002 per WC, 0,4998 per JR: atteso 0,002 e 0,5). Conferma la ridondanza guadagno/sigma del brief (sez. 6) e che il ciclo interno la assorbe correttamente.
- **Recovery (solo verifica del codice)**: con dati generati dal modello stesso (senza rumore) il fit ritrova i parametri con errore ~1e-6 (WC, JR, gradiente): l'ottimizzatore e il ciclo interno funzionano. NON dice nulla sull'identificabilita' sui dati veri.
- **Costo computazionale** (68 regioni sintetiche): una valutazione della loss ~0,2 s (WC) / ~0,4 s (JR) dopo ottimizzazioni (diagonalizzazione dei blocchi, frequenza di taglio per Nyquist, Newton diretto); un fit DE ~1000-5000 valutazioni = minuti. Simulazione non lineare 68 regioni ~ secondi per secondo simulato.
- **Pesi in frequenza**: proposta `log_freq` (w ~ 1/f, ogni ottava pesa uguale) per evitare che beta domini per numero di bin; NON ancora deciso con Pietro.
- **Null** (`src/nulls.py`): rimescolamento con scambio di archi (grado e distribuzione dei pesi conservati, relazione peso-distanza per rango; la forza per nodo NON e' conservata esattamente), geometrico exp(-d/lambda) con densita' opzionale, ritardi rimescolati/uniformi/nulli, gradiente permutato / spin (richiede centroidi sulla sfera, non ancora calcolati) / mappa postero-anteriore. Domanda aperta: scala dei pesi del null geometrico (i pesi ENIGMA sono gia' log: confrontare con exp(-d/lambda) richiede una scelta dichiarata).
- **Ritardi in simulazione**: arrotondati a multipli di dt (minimo 1 passo); Heun usa l'input esatto al passo successivo perche' d>=1.

### 2026-12-27 Recupero parametri WC (anatomia vera, 10 prove, limiti larghi)
L'errore coi parametri veri e quello trovato coincidono in 10/10 (l'ottimizzatore va bene, rumore atteso ~0,005): lo spettro da solo non fissa G e spinta (errori correlati 0,74; correlazione vero-stimato G 0,58, spinta 0,31, velocita' 0,73). WC batte JR 10/10. Indizio non concluso: con velocita' lenta recupero quasi esatto. Quindi niente affermazioni sul valore di G.

### 2026-12-28 Recupero parametri JR (anatomia vera, 10 prove, limiti larghi)
Velocita' ritrovata quasi esattamente (errore assoluto mediano 0,001, correlazione 1,00); G entro circa 20% in 7 prove su 10 ma correlazione 0,34, spinta 0,67: nelle 3 prove sbagliate G e spinta si compensano. Errore sempre al livello del rumore (0,0043-0,0051). JR batte WC 10/10. Caso migliore (dati dello stesso modello, senza fondo): per JR si puo' commentare la velocita', non il valore di G.

### 2026-12-28 Inferenza: resta la stima puntuale
Non e' bayesiana: minimo dell'errore sul log-spettro (scansione di k, evoluzione differenziale, Nelder-Mead). Pietro: la mappa bayesiana su griglia (G, spinta, k) si fara' piu' avanti solo se serve. Costo misurato per valutazione: WC 0,11 s, JR 0,16 s (fattibile). Avvertenza: la larghezza degli intervalli dipende dal rumore assunto, e sui dati veri domina l'errore del modello.

### 2026-12-27 Estrazione LEMON completa
140 soggetti su 143; epoche buone per soggetto: mediana 230, min 62; canali interpolati media 2,7, max 12. Esclusi: sub-010126 (nessuna epoca a occhi chiusi), sub-010203 (manca `events.tsv`), sub-010321 (16 epoche buone). Contenuto: `log_psd` (140 x 29 frequenze x 61 canali), `imcoh` (140 x 61 x 61). Report: `results/qc_lemon/report/lemon_features_report.md`.

### 2026-12-28 Pulizia EEG rivista (decisione di Pietro) e sincronia a tutte le frequenze
I canali anomali si cercavano sul grezzo col riferimento FCz: falsi allarmi (FC1/FC2 "piatti", frontali per derive lente). Ora: passa-alto 1 Hz + riferimento medio per la ricerca; ICA che toglie le componenti con |r| > 0,5 con VEOG (max 3; soglie non ottimizzate, componenti orizzontali possono restare). Nuova estrazione: 140 soggetti, interpolati media 1,7 (prima 2,7), 1 componente occhi a testa; frontali 2-4 Hz a 0,56 di prima, occipitali alfa invariati (0,99). Sincronia: split-half r 0,61-0,94 tra 2 e 30 Hz (salvata in `imcoh_full`; confronto col modello per frequenza, NON nel fit). Dubbio residuo: PO8/PO9/PO10 sostituiti in 13-19 soggetti, causa non controllata.

### 2026-12-24 Avvertenze sull'anatomia
- Nella figura del connettoma i frontalpole (e entorinali) sembrano isolati solo perché i loro archi stanno sotto la soglia di disegno (top 25%).
- Il gradiente h (standardizzato prima di usare gamma) correla 0,58 con la posizione antero-posteriore: il null postero-anteriore è quindi necessario.

### 2026-12-27 Accoppiamento JR controllato sul codice di The Virtual Brain
TVB (`jansen_rit.py` + `coupling.SigmoidalJansenRit`, ramo master) fa come `src/network.py`: sigmoide della differenza ritardata y1-y2 di ogni regione sorgente, somma pesata dal connettoma, aggiunta nell'equazione di y4 (x A a); sigmoide con massimo 0,005/ms = 5/s, v0 6, r 0,56. David & Friston 2003 NON letto: non citarlo per questo.

### 2026-12-27 Modello e dati vanno misurati con la stessa finestra
Le epoche da 2 s (Hann) allargano i picchi: su un nodo con picco stretto (smorzamento 0,01) lo spettro esatto e quello visto dalla finestra differivano di ~1,1 in log a 10 Hz. Il modello ora passa per la stessa finestra (`FitSpec.window_s`); errore contro il riferimento <0,5%, costo 2-3x.

### 2026-12-26 Decisioni di Pietro e risultati nuovi
- **Decisioni**: (a) pesi in frequenza = 1/f (CONFERMATO); (b) limiti dei parametri: prima fit con limiti LARGHI (solo positivita' e un tetto lontano + stabilita'), poi si controlla se la soluzione e' biologicamente sensata (`describe_solution`: tau effettivo, picco, regime, drive effettivo); (c) invece di intervalli di confidenza: dal minimo ci si allontana passo passo in ogni parametro, riottimizzando gli altri, e si riporta il valore al quale lo STATO cambia (regime o banda del picco) o la rete diventa instabile; (d) per le scelte "tutte e 2, e' piu' realistico" ho implementato entrambe le opzioni sia per l'EEG di WC (E ed E-I, `observe`) sia per il null geometrico (stessa scala dei pesi ed exp(-d/lambda)); l'attribuzione della frase e' mia, da confermare con Pietro.
- **Errore di recupero esatto**: il "3%" era la tolleranza del test, l'errore vero era ~1e-6 (loss ~1e-14); test stretti a 0,1%.
- **Con limiti larghi la DE da sola si blocca in valli sbagliate** (WC: time_scale ~3, loss 3,07 contro 1e-16 della soluzione vera; JR no). Rimedio: `scan_time_scale` = scansione log della scala temporale con (G, drive) ottimizzati per ciascun valore, i migliori diventano la popolazione iniziale. Con questo WC e JR ritrovano la soluzione vera con limiti larghi (rete 10 regioni, ~1 min).
- **Connettivita'** (`src/connectivity.py`): analitica, zero a G=0 per costruzione, positiva e molto piu' grande con i ritardi che senza; su sintetici piccoli la topografia coincide con la simulazione (test lento). Il livello assoluto non si confronta (dipende dal fondo).
- **Costo**: 68 regioni, un null rifittato ~10 min con 10 processi; analisi completa (fit + esplorazione + 7 null) ~1-1,5 h per modello. La suite lenta con CPU occupata ha richiesto 42 min per 4 test.

### 2026-12-28 Controllo formula vs simulazione (codice pronto: `scripts/10_formula_vs_simulation.py`; da lanciare dopo i fit)
Il fit usa SOLO la formula lineare, quindi i parametri trovati sono i migliori per la formula. Con quegli stessi parametri si confrontano tre spettri: D = dati, F = formula, S = simulazione della rete completa (stessi elettrodi, stessa finestra di 2 s).
- F contro S (non usa i dati): la formula è giusta lì? S contro D: il modello vero somiglia ai dati? F contro D: errore minimizzato dal fit.
- Lettura: F-S piccolo e F-D piccolo = bene; F-S piccolo e F-D grande = il modello non fitta (solo nella zona stabile); F-S grande = i parametri non valgono per il modello, va rifinito simulando attorno al punto, prima di giudicare il modello.
- "Piccolo" (soglie proposte): F-S < 1/10 di F-D e vicino al rumore di simulazione (~0,001); F-D vicino alla differenza tra due metà dei soggetti. Più figura dei tre spettri sovrapposti.
- Durata simulazione: 2000 s (1000 pezzi), rumore nell'errore ~0,001; stima da 10 s cronometrati su 68 regioni, 1 thread: WC ~5 min, JR ~6 min.
- Da decidere: ampiezza del rumore sigma nella simulazione (il guadagno g la assorbe): provare 2-3 livelli e vedere da quale la formula si rompe.
- Zona stabile: (a) frazione dei limiti stabile (griglia G, spinta, k; script da scrivere); (b) distanza della soluzione dal confine (conta di più; l'esplorazione di 06 dovrebbe già darla). Soluzione sul confine -> simulare anche appena oltre.
- Rifare tutto il fit simulando costerebbe ~500 volte di più per prova: non conviene, semmai rifinitura locale.

### 2026-12-30 Reimpostazione: prima si chiude la capacità
**Impostazione.** Lo studio dei soli valori dei parametri è debole (diversi non si recuperano). La domanda è: fin dove arriva ciascun nodo e cosa gli serve. Scala: capacità (fit su entrambi) → predizione (fit solo spettro, mappa mai vista) → anatomia (rete rimescolata, rifittata).
**Dividere i soggetti** vale per persone nuove ma è un test quasi impossibile da fallire (medie di 70 e 70 quasi identiche): non dice che il modello ha catturato un meccanismo.
**Stato della domanda 1:** fallita nella versione provata (mappa mai sopra il riferimento senza sincronia; spettro 1,37-1,42 contro tetto 1,09; forza 0,7-0,9). NON dimostra che WC/JR non possano: recupero della mappa mai provato, ottimizzazione fragile (17/60 fermati, dipendenza dalla partenza), un solo peso della sincronia, fit per regione mai controllati con la simulazione non lineare.
**Velocità e connettoma** = iperparametri esterni fissi (Pietro). 5 m/s viene dalla letteratura, non dai nostri dati: le conclusioni valgono "con questa anatomia".

**Criterio di chiusura:** contano spettro e mappa riprodotti, non i parametri (combinazioni diverse possono dare gli stessi dati); il recupero dei parametri si riporta a parte e decide se interpretarli. Soglie (proposte mie, fissate prima dei fit):
- dati finti: correlazione mappa >= 0,9 ed errore spettro <= 1,09;
- dati veri: mappa >= riferimento + 0,1 sui soggetti di verifica, spettro non peggiore del fit solo spettro di oltre il 10%.

| esito | conclusione |
|---|---|
| finti: non ritrova la mappa nemmeno da sola | fit o misura non funzionano: sistemare prima |
| finti: sola sì, con lo spettro no | problema nel combinare i due errori |
| finti sì, veri sola mappa no | il modello, con questa anatomia, non la produce |
| veri: separati sì, insieme no | capace di ognuna ma con parametri incompatibili (risultato) |
| veri: insieme sì | domanda 1 chiusa in positivo |

**La formula** (spettro lineare): teoria standard dei sistemi lineari con rumore, era nel brief §10 senza citazione. La citazione per la tesina è da verificare.
La penalità non va più scelta sui soggetti di verifica: serve un terzo gruppo.

### 2026-12-30 Disegno dell'esperimento (deciso con Pietro; sostituisce soglie e fit di capacita' qui sopra)
[superato 2026-12-30: i criteri "mappa >= riferimento + 0,1" e i tre fit di `14_capacity.py`; la mappa si confronta ora sull'eccesso di sincronia e le soglie vanno rifissate]
- **Domanda:** quali ingredienti servono a WC e quali a JR per produrre un EEG a riposo realistico. Si puo' modificare/aggiungere al modello finche' non funziona.
- **Dati:** train / validazione / test di soggetti (proposta 70/35/35); il test resta chiuso finche' train e validazione non danno un buon risultato.
- **Realistico** = spettro per canale (nel fit) + sincronia corretta (la sincronia e' indispensabile) + picco per canale e globale (controllo). Spettro globale e per canale riportati sul test e nelle ablazioni.
- **Sincronia corretta:** x = |Im C|, parte fasulla b = sqrt((1 - Re C^2)/(2N)) * sqrt(2/pi); si confronta x - b su dati e modello. Serve salvare la parte reale: rifare l'estrazione.
- **Limiti:** letteratura un po' allargata, penalita' morbida fuori intervallo (si riporta di quanto si esce); rigidi solo positivita' e stabilita'.
- **Connettoma:** provare logaritmico (com'e') e lineare (exp, base e assunta).
- **Tra aree:** viaggia la scarica eccitatoria; arriva a eccitatori con peso (1-beta) e a inibitori con peso beta (quote, scelta di Pietro). beta deve poter essere per connessione; primi fit con un valore solo (da confermare). beta = 0 = modello vecchio. Vantaggio per connessione: il totale resta fissato dal connettoma.
- **Lettura EEG:** JR y1-y2; WC ingresso netto a E (E come controllo).
- **Costanti interne del nodo:** addestrabili, uguali in tutte le regioni; il codice deve permettere da subito il valore per regione (e per connessione per beta).
- **Parametri per regione:** spinta, scala temporale, ampiezza del rumore. Rumore bianco e indipendente, per ora.
- **Ordine:** molte partenze gia' nel primo fit (ottimi diversi, bacini) -> ablazioni con nuovo fit -> studio attorno agli ottimi (un parametro variato, altri fissi; qualche fit da valori vicini).
- Un modello senza sincronia e' un'informazione solo se si e' mostrato che il metodo avrebbe potuto trovarla.
- **Versioni dei risultati:** stesse scelte = si riprende; contatore `versione` alzato a mano per rifare.
- **beta, livelli scelti da Pietro** [supera "un valore solo da confermare"]: uno (default) / mittente-ricevente / tipi di regione (N e velocita' di raffreddamento nel config, scelti in validazione) / libero per connessione. Piu' beta = 0 come ablazione.
- **Scelta del modello:** validazione (il piu' semplice entro la variabilita' tra partenze) piu' AIC/BIC con assunzioni dichiarate. La validazione su medie di gruppo e' poco severa.
- **Fondo di misura limitato** alla potenza piu' piccola misurata (2026-12-30, trovato provando il codice su dati finti): senza limite l'esplorazione copriva il modello col fondo (guadagno ~0, gradiente nullo, fit fermo).
- **Sincronia corretta e gradiente:** per |Im C| piccola l'eccesso cresce col quadrato, quindi il gradiente si annulla a sincronia zero: un fit che parte senza sincronia puo' non trovarla. Da tenere d'occhio nel recupero.
- Letteratura (solo riassunti di ricerca, articoli non letti): DCM del gruppo di Friston ha connessioni tra aree anche verso interneuroni inibitori.

### 2026-12-30/31 Ramo `ottimizzazione`: come si e' arrivati al metodo di fit (storia completa)
Numeri: `risultati.md` §2026-12-31. Spiegazione lunga con formule, scritta per Pietro: documento «Branch ottimizzazione: cosa cambia rispetto a main» (https://claude.ai/artifact/UjY126VU4XCCqiywMBCu8o).

**1. Il problema di partenza.** Dopo il refactoring (su `main`) il recupero sui finti non riusciva: partenze di Sobol + Adam davano risultati molto diversi, spesso senza sincronia, e molti fit si fermavano per instabilita'. Il paesaggio e' ripido, pieno di zone instabili e con direzioni di scala molto diversa.

**2. Tentativi che non hanno risolto** (scritti, provati, poi tolti): ricerca evolutiva CMA-ES sui parametri globali (guadagno modesto); penalita' vicino all'instabilita'; fit a tappe (prima spettro, poi sincronia).

**3. La soluzione: Levenberg-Marquardt a imbuto.** L'errore e' una somma di quadrati e i parametri sono circa 215: conviene la Jacobiana. Imbuto: 200 partenze x 15 passi (meta' con spettro lisciato 8 Hz), le 25 migliori x 40 (3 Hz), 8 x 250 senza lisciatura, 3 giri di salti (4 genitori x 5 figli x 40), le 3 migliori ancora x 250; tetto 9150 passi. A 6 regioni arriva al livello dei parametri veri, dove Adam no. I numeri dell'imbuto sono scelte non ottimizzate.

**4. Portarlo sulla GPU** (Pietro prova su Colab, Tesla T4; il fit vero andra' sulla RTX 5080).
- Derivate in avanti a lotti (`torch.func`): parametri pochi, residui circa 55.000.
- Equilibrio derivato con un passo di Newton dal punto risolto; sistema lineare derivato con dZ = A^-1 (dB - dA Z), riusando inversa e soluzione: Jacobiana a 68 regioni da 8,8 a 0,96 s.
- Spettri e Jacobiana in singola; equilibrio e stabilita' sul processore in doppia. Accettare i passi in doppia costerebbe ~6%: Pietro ha scelto di no.
- `magma_zgetrf_batched` va in errore di memoria sulla T4 (137 matrici complesse 68x68): sostituito da Gauss-Jordan proprio (`modello/algebra.py`). Primo sospetto (controllo di stabilita') sbagliato. **Non ancora provata** la libreria alternativa cuSOLVER.

**5. Accelerazioni provate e scartate: Broyden e geodetica** (Transtrum e Sethna, arXiv 1201.5885). Il primo confronto e la prima prova sui passi davano risultati falsi sulle partenze a caso per un difetto dello script di prova (parametri con le costanti, 215, travasati in un modello da 210). Corretto e rifatto: nessuna variante dimostrata migliore (togliendo una partenza la classifica si ribalta). Pietro: resta LM semplice.

**6. Decisioni di Pietro sull'esperimento (2026-12-30/31).**
- Un solo metodo nel codice, niente resti. LM anche per lo studio attorno agli ottimi (Adam da vicino tornava 0 volte su 4).
- beta: tutti i livelli (zero, **uno = predefinito**, mittente/ricevente, tipi di regione con temperatura, per connessione).
- Variabilita': l'imbuto del modello completo si ripete con **3 semi**; le ablazioni **una volta sola** (confermato). Si usa la soluzione migliore sul train tra tutte; nelle ablazioni si confronta la **media dei migliori** delle ripetizioni (il migliore di 3 contro 1 favorirebbe il completo).
- Bacini: studio a parte (`bacini`, da chiedere) con partenze indipendenti senza selezione; le soluzioni finali dell'imbuto sono «parenti» e non misurano il bacino.
- Il recupero sui finti si lancia da solo e si guarda prima del resto (la pipeline non si blocca da sola); si giudica `errore_fit` contro `errore_dei_veri`, non la mappa alfa (sui finti e' rumore).
- Serve seguire gli esperimenti a colpo d'occhio: scopo di ciascuno e stato, globale e singolo (`utili/monitor.py`).
- Test del modello non sul suo PC: script brevi per Colab.

**7. Cosa NON e' dimostrato.** L'imbuto completo a 68 regioni non e' mai stato eseguito; nessun fit del ramo ha visto dati veri; il codice finale non e' stato eseguito (solo sintassi e import) prima della prova `colab_prova.py`, lanciata il 2026-12-31. Parametri non identificabili: conclusioni su spettro e sincronia, non sui valori.

**Lezioni.** Non dire «risolto» per prove piccole sui finti; controllare che uno script di confronto usi gli stessi parametri del modello che dice di provare; non proporre scelte sulla base di una sola partenza.

