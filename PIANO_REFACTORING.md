# Piano di refactoring

Data: 2026-12-30. Stato: **eseguito (parte "scrivere il codice")**; l'esperimento sull'altro PC e' da fare.

Refactoring = riorganizzare il codice e adattarlo all'esperimento nuovo.
Le righe marcate **[DA DECIDERE]** sono raccolte anche in fondo.

---

## 0. In breve

**Domanda:** quali ingredienti servono a Wilson-Cowan (WC) e quali a Jansen-Rit (JR) per produrre un EEG a riposo realistico?

**Percorso:** dati → anatomia → modello → controlli del codice → molte partenze → ablazioni → studio attorno agli ottimi → test finale.

**Tre regole:**
1. WC e JR passano per lo stesso identico codice. Cambia solo il file del nodo.
2. Il test resta chiuso fino alla fine.
3. Ogni controllo produce una figura.

---

## 1. Com'è oggi e cosa non va

| Problema | Effetto |
|---|---|
| Due motori di fit (`fitting.py`: 3 parametri; `regional.py`: per regione) | due comportamenti da tenere allineati |
| 19 script numerati e di disegno, alcuni dipendono dai risultati di altri | non si capisce cosa lanciare e in che ordine |
| Divisione dei soggetti in due metà | manca il gruppo di test |
| Sincronia confrontata senza togliere la parte fasulla | un modello senza sincronia arriva a circa 0,39 di correlazione |
| Si salva solo la parte immaginaria della coerenza | la parte fasulla non si può calcolare sui dati |
| Connettività tra aree solo verso gli eccitatori | manca β |
| Costanti del nodo scritte fisse in `regional.py` | non si possono addestrare |
| `requirements.txt` non contiene `torch` | su un PC nuovo il fit non parte |
| In questa cartella manca `data/` | qui non si può eseguire nulla sui dati veri |

---

## 2. Struttura nuova

### 2.1 Un solo punto di comando

```
python esegui.py configs/pipeline.yaml            esegue le fasi scelte
python esegui.py configs/pipeline.yaml --prova    versione minuscola con dati finti, per controllare che giri
```

In `pipeline.yaml` si sceglie tutto. Esempio (la forma esatta si definisce scrivendo il codice):

```yaml
fasi: [dati, controlli, fit, ablazioni, attorno]     # il test si chiede a parte
dati: {sorgente: lemon}                              # oppure: finti
nodi: [wc, jr]
connettoma: log                                      # log | lineare
parametri:                                           # default, modificabili
  G:      {livello: uno}
  beta:   {livello: uno}
  spinta: {livello: regione}
fit: {partenze: 30, passi: 1500}
ablazioni: [rete, connettoma_rimescolato, beta_zero]
```

### 2.2 Cartelle e file

```
esegui.py              l'orchestratore: legge la scelta e lancia le fasi nell'ordine giusto
configs/
  pipeline.yaml        cosa fare
  limiti.yaml          intervalli di letteratura, con la fonte
scripts/               un file per fase, lanciati da esegui.py (ciascuno anche da solo)
  anatomia.py  dati.py  controlli.py  fit.py  ablazioni.py  attorno.py  test.py
src/
  anatomia/   connettoma.py  ritardi.py  leadfield.py
  dati/       pulizia.py  estrazione.py  divisione.py  finti.py
  modello/    nodo_wc.py  nodo_jr.py  parametri.py  rete.py  stabilita.py  simulazione.py  osservazione.py
  misure/     spettro.py  picco.py  sincronia.py        (uguali per dati e modello)
  fit/        errore.py  limiti.py  partenze.py  ottimizzatore.py
  analisi/    bacini.py  ablazioni.py  attorno.py  confronto.py
  figure/     un file di disegni per fase
  utili/      progresso.py  log.py  esecuzioni.py
tests/
results/
```

Una cartella raccoglie più file con compiti diversi sullo stesso argomento.
`modello/` contiene le equazioni, con ogni pezzo accendibile e spegnibile.
Le ablazioni non stanno lì: sono scelte in `pipeline.yaml` ed eseguite da `analisi/ablazioni.py`.

### 2.3 Risultati versionati

La configurazione ha un nome e un contatore `versione`, che si aumenta solo a mano.
Ogni esecuzione è identificata da **scelte + versione**.

```
results/esecuzioni/<nome>_<sigla delle scelte>_v<versione>/
  config.yaml   copia esatta delle scelte
  info.json     versione del codice (git), seme, dati usati, durata
  <fase>/{figure,tabelle,report,grezzi}/
results/registro.csv    una riga per esecuzione: cosa è cambiato e risultato
```

- Stesse scelte e stessa versione: l'esecuzione riprende da dove era.
- Scelta diversa o versione aumentata: cartella nuova, si rifà. Nulla viene sovrascritto.
- Stesse scelte e versione ma codice cambiato: si ferma e chiede di aumentare la versione, per non mescolare risultati di codici diversi.
- Se cambia solo l'elenco delle ablazioni, il fit del modello completo si riusa.
- In git vanno scelte, info, report, tabelle e registro; figure e file pesanti no.

---

## 3. Il modello da scrivere

### 3.1 Parametri

"Livello" = quanti valori diversi ha il parametro.

| Parametro | Significato | Default | Il codice permette |
|---|---|---|---|
| G | forza generale del collegamento | uno | uno |
| β | quota del segnale in arrivo che va agli inibitori (0-1) | uno | uno, mittente/ricevente, tipi di regione, per connessione (3.6) |
| spinta | ingresso medio dall'esterno non modellato (soprattutto talamo) | per regione | uno, per regione |
| scala temporale | quanto è veloce la popolazione | per regione | uno, per regione |
| rumore | forza delle fluttuazioni in ingresso | per regione | uno, per regione |
| costanti del nodo | pesi e tempi interni | uguali in tutte le regioni | uno, per regione |
| guadagno, fondo | misura: scala e rumore dello strumento | uno | uno |

Fissi: connettoma, distanze, velocità (5 m/s), leadfield, rumore bianco e indipendente.

### 3.2 Costanti del nodo da addestrare

Alcune costanti fanno quasi lo stesso lavoro di altri parametri: addestrarle tutte renderebbe i valori illeggibili. Proposta:

| Nodo | Si addestrano | Restano fisse | Perché |
|---|---|---|---|
| WC | c_ee, c_ei, c_ie, c_ii, τ_I/τ_E | soglie e pendenze delle sigmoidi | i pesi e il rapporto dei tempi decidono il ritmo |
| JR | B/A, b/a, C | e0, v0, r | A e a da soli si confondono con rumore, guadagno e scala temporale |

Sono tutti addestrati insieme: la virgola significa "e". La barra è un rapporto: B/A significa che si addestra quanto B vale rispetto ad A, con A fisso (lo stesso per b/a e τ_I/τ_E).
WC ha 5 valori in più, JR 3. La differenza va dichiarata.

### 3.3 Collegamento tra aree

La regione j manda la sua scarica eccitatoria. La regione i la riceve in due punti:
- agli eccitatori, con peso G · (1 − β) · C_ij
- agli inibitori, con peso G · β · C_ij

Con β = 0 si ritrova il modello di oggi. Con β per connessione il totale G · C_ij resta fissato dall'anatomia e β decide solo la destinazione.

**WC**
```
τ_E/k_i · dE_i/dt = -E_i + S_E( c_ee E_i - c_ei I_i + P_i + G Σ_j (1-β_ij) C_ij E_j(t-ritardo) ) + rumore
τ_I/k_i · dI_i/dt = -I_i + S_I( c_ie E_i - c_ii I_i       + G Σ_j  β_ij    C_ij E_j(t-ritardo) )
```

In JR, come in WC, ogni regione ha più popolazioni di neuroni mescolate nello stesso pezzo di corteccia: non sono sottozone. β è la quota delle fibre in arrivo che fa sinapsi sugli interneuroni inibitori invece che sui piramidali.

**JR:** la parte verso gli inibitori passa prima per una sinapsi eccitatoria (variabile nuova z_i), poi entra nella loro sigmoide: S(C3 y0_i) diventa S(C3 y0_i + z_i).

**Conto del costo.** Nella formula lineare le variabili degli inibitori si possono eliminare a mano. Resta un solo sistema 68 × 68, come oggi, con un peso effettivo:

```
peso_ij(f) = [ (1-β_ij) - q_i(f) · β_ij ] · C_ij · ritardo
```

`q_i(f)` è quanto gli inibitori della regione i riportano indietro il segnale a quella frequenza; ha una formula per WC e una per JR. Quindi β non dovrebbe rallentare il fit. Questa derivazione è mia: va verificata contro la simulazione (fase 3).

Con circa 1400 connessioni, β per connessione aggiunge circa 1400 valori per modello. Il codice lo permetterà, ma difficilmente saranno recuperabili. Via di mezzo possibile: β = funzione(chi manda) + funzione(chi riceve), 136 valori.

### 3.4 Cosa si legge come EEG

| Nodo | Segnale | Controllo |
|---|---|---|
| JR | y1 − y2 | y1 |
| WC | ingresso netto agli eccitatori: c_ee E − c_ei I + P + arrivi dalle altre aree | E |

L'ingresso netto di WC non è smussato da una sinapsi, quello di JR sì. Si scrive subito anche uno **smussamento sinaptico**, spento di default, da accendere se serve. Su un nodo singolo si confrontano gli spettri di E, ingresso netto e ingresso smussato, con figura.

### 3.5 Connettoma

Due versioni, stessa normalizzazione (forza media in ingresso = 1):
- **log:** la matrice ENIGMA com'è;
- **lineare:** esponenziale dei soli collegamenti esistenti (base naturale assunta, non dichiarata dagli autori).

### 3.6 Livelli di β

| Livello | Formula (i riceve, j manda) | Numeri addestrati |
|---|---|---|
| 1. uno solo (default) | β_ij = β | 1 |
| 2. mittente/ricevente | β_ij = σ(b0 + u_i + v_j) | 137 |
| 3. tipi di regione | β_ij = Σ_a Σ_b r_ia · T_ab · s_jb | 16 + 544 (4 tipi) |
| 4. libero per connessione | β_ij = σ(θ_ij) | circa 1400 |

Livello 3: r_i = tipo di ricevente della regione i, s_j = tipo di mittente di j (frazioni che sommano a 1, da softmax), T = tabella 4×4 dei β. Il fit addestra T e le appartenenze insieme.
Per non restare a metà tra due tipi: partenza con piccole differenze casuali, "temperatura" che scende durante il fit, poi appartenenza fissata al tipo più forte e T rifinita. Il rapporto dice quanto era netta ogni regione e quanto si perde fissandola. Più partenze.

---

## 4. Dati e misure

I dati LEMON non sono su questo PC: qui si scrive la logica, ricavata dal codice di oggi (`lemon.py`), e si prova su dati finti e su un file BrainVision finto. L'estrazione vera si fa sull'altro PC.

### 4.1 Divisione dei soggetti
140 soggetti: **70 train, 35 validazione, 35 test**, seme 69, salvata in un file e mai più cambiata.
- train: su questi si addestra;
- validazione: per scegliere tra versioni del modello;
- test: `scripts/test.py` è l'unico che lo legge, e chiede una conferma esplicita.

### 4.2 Estrazione da rifare
La pulizia dell'EEG resta quella di oggi. Per ogni soggetto si salva in più la **parte reale** della coerenza, per ogni frequenza. Servono i file originali LEMON.

### 4.3 Le misure

| Misura | Come si calcola | Uso |
|---|---|---|
| Spettro per canale | logaritmo della potenza, 2-30 Hz, peso 1/f | fit |
| Sincronia corretta | x − b, con x = \|Im C\| e b = √((1 − Re C²)/(2N)) · √(2/π), N = epoche del soggetto | fit |
| Picco, per canale e globale | si toglie il fondo che scende con la frequenza (retta in scala log-log), poi si cerca il massimo; se non sporge, "nessun picco" | controllo |
| Spettro globale | media dei canali | controllo |

`b` si calcola per ogni soggetto e poi si fa la media. Per il modello si usa lo stesso stimatore dei dati.

### 4.4 Quando è "realistico" (provvisorio)
Valori di partenza, scritti nella configurazione. Si guardano e si interpretano sui risultati; ogni cambio resta nel registro. Partenza:
- spettro: errore entro il 10% sopra il tetto;
- sincronia: correlazione della mappa corretta almeno all'80% del tetto, forza tra 0,8 e 1,2 volte quella dei dati;
- picco: entro 1 Hz in almeno il 90% dei canali che hanno un picco.

---

## 5. Fit

**Errore totale** = errore di spettro / tetto + errore di sincronia / tetto + penalità.
Il tetto è l'errore tra due gruppi di persone vere: 1 significa "sbaglio quanto un gruppo sbaglia a prevedere l'altro". Rende confrontabili i due errori. Non è la distanza dal modello vero, che nessuno conosce.

**Penalità dei limiti:** zero dentro l'intervallo di letteratura allargato (15% per lato), cresce col quadrato fuori. Il rapporto riporta quali parametri escono e di quanto. Rigidi solo positività, 0 ≤ β ≤ 1 e stabilità.

**Valore centrale:** non si calcola a parte, è un parametro addestrato insieme agli scostamenti. Valore della regione = centrale × exp(scostamento), con scostamenti a media zero. Parte dalla migliore esplorazione con parametri uguali ovunque.

**Differenze tra regioni** (spinta, scala temporale, rumore, e le costanti se messe per regione): una penalità leggera tira il valore di ogni regione verso quello comune, per evitare valori sparsi a caso. Il suo peso si sceglie in validazione.

**Partenze:** molte, sparse su tutto l'intervallo (proposta: 30 per modello, da ridurre se il tempo non basta). Il numero vero si decide dopo aver cronometrato un fit.

**Ottimi e bacini.** Per ogni partenza si salva dove è arrivata. Poi:
- due ottimi sono "lo stesso" se producono EEG quasi uguale **e** hanno parametri simili;
- EEG uguale con parametri diversi = soluzioni equivalenti: il parametro non è leggibile;
- quota di partenze che arriva a ogni ottimo = grandezza del suo bacino;
- figura: mappa degli ottimi e tabella dei bacini.

---

### 5.1 Parametri e iperparametri

- **Parametri** (dal fit, sul train): G, β o i suoi numeri, spinta, scala temporale, rumore, costanti addestrabili, guadagno, fondo.
- **Iperparametri** (dalla validazione): numero di tipi N, velocità di raffreddamento, peso della penalità tra regioni, passo del fit.
- **Scelte di struttura** (dalla validazione): livello di ogni parametro, connettoma log o lineare, lettura, smussamento.
- **Fissi**: divisione dei soggetti, seme, velocità di conduzione, 15% sui limiti, pesi in frequenza, pesi tra spettro e sincronia, soglie di realismo.
- **Costo di calcolo** (quanto basta, non si scelgono): partenze e passi.

In validazione si usa sempre la stessa misura: errore di spettro / tetto + errore di sincronia / tetto, senza penalità.
Si sceglie il modello più semplice tra quelli che distano dal migliore meno di quanto variano le partenze.
Un iperparametro alla volta, non tutte le combinazioni.
**Criterio tipo BIC** (errore + prezzo per ogni parametro), da affiancare alla regola sopra. Il BIC classico non vale così com'è: i dati sono correlati (quanti punti indipendenti?) e la penalità tra regioni riduce i parametri effettivi. Il codice salva errore per soggetto e numero di parametri, così il criterio si può definire e ricalcolare dopo senza rifare i fit.
Si riportano **AIC** = 2k − 2 ln L e **BIC** = k ln n − 2 ln L (k = parametri, n = dati indipendenti, L = verosimiglianza); il BIC punisce di più i parametri in più. Assunzioni da dichiarare nel rapporto: errori gaussiani (serve per L), come si stima n, se k conta tutti i parametri o quelli effettivi. Sono un'indicazione accanto alla validazione, non sostituiscono la scelta.

---

## 6. Ablazioni

Il modello completo è quello dei default. Si toglie una componente, **si rifà il fit**, si guarda se le prestazioni restano. La pipeline permette anche il verso opposto: aggiungere un pezzo e vedere se migliora.

| Ablazione | Come |
|---|---|
| Rete | G = 0 |
| Connettoma | rimescolato; basato solo sulla distanza |
| Scala del connettoma | log contro lineare |
| Ritardi | nulli; uguali per tutti |
| Inibizione tra aree | β = 0 |
| Spinta regionale | uguale ovunque |
| Scala temporale regionale | uguale ovunque |
| Rumore regionale | uguale ovunque |
| Costanti addestrabili | rimesse al valore di letteratura |

Stesse partenze e stessi passi del modello completo. Una componente **serve** se toglierla peggiora più di quanto i fit variano tra le partenze. Risultato: una tabella componente × (WC, JR) × (spettro, picco, sincronia).

## 7. Studio attorno agli ottimi

Solo per i parametri risultati necessari:
1. se ne varia uno, gli altri fissi all'ottimo; si registrano spettro, picco, sincronia e stabilità (figura per parametro);
2. qualche nuovo fit da valori vicini: gli altri parametri compensano?

---

## 8. Fasi del lavoro

### 8.1 Su questo PC: scrivere il codice

Solo prove minuscole (poche regioni, pochi passi, dati finti), nessuna conclusione scientifica.
`torch` qui non è installato: serve per provare il fit.

| Fase | Cosa faccio | È finita quando |
|---|---|---|
| 0. Sicurezza | etichetta git; salvo i numeri del codice di oggi su anatomia finta | etichetta e numeri esistono |
| 1. Struttura | cartelle nuove, orchestratore, risultati versionati | `--prova` attraversa fasi vuote |
| 2. Dati | pulizia, parte reale, divisione in tre, misure, dati finti | test su file BrainVision finto; figura della parte fasulla a sincronia zero |
| 3. Modello | livelli, β, costanti, lettura WC, smussamento, connettoma lineare | con β = 0 e costanti standard = numeri salvati; formula = simulazione su rete piccola |
| 4. Fit | errore, limiti, partenze, ottimizzatore, bacini | su una rete piccola finta l'errore scende e i file escono |
| 5. Analisi | ablazioni, studio attorno, test finale | `--prova` completa dall'inizio alla fine |

### 8.2 Sull'altro PC: l'esperimento

Estrazione dei dati, tetti, cronometro di un fit, recupero sui dati finti a grandezza piena, fit, ablazioni, test (una volta sola).

Ogni modifica al modello va nel registro: cosa è cambiato, perché, risultato in train e validazione.

---

## 9. Cosa succede ai file di oggi

| File | Destino |
|---|---|
| `src/anatomy.py`, `lemon.py`, `features.py`, `observation.py` | restano, spostati nelle cartelle nuove |
| `src/regional.py`, `network.py`, `linear_spectra.py`, `diagnostics.py`, `simulate.py` | riscritti in `modello/` e `fit/`; il codice di oggi fa da riferimento |
| `src/nodes.py` | diviso in `nodo_wc.py` e `nodo_jr.py` |
| `src/nulls.py` | la parte sul connettoma e sui ritardi va nelle ablazioni |
| `src/progress.py`, `warnlog.py` | in `utili/`; `versions.py` sostituito da `esecuzioni.py` |
| `src/fitting.py`, `pipeline.py`, `exploration.py`, `connectivity.py`, `plots.py`, `synthetic.py`, `config.py` | tengo le parti usate, il resto si elimina |
| script 00, 01, 05 | diventano `anatomia.py` e `dati.py` |
| script 02 (nodo singolo) | diventa parte di `controlli.py` |
| script 03, 04, 06-14, `.sh`, `plot_*.py` | eliminati; restano recuperabili dall'etichetta git |
| `results/` | i vecchi risultati vanno in `results/archivio/` |
| `memory/`, `brief`, `presentazione/` | non si toccano (la memoria si aggiorna) |

Il codice vecchio si elimina (recuperabile dall'etichetta git).

---

## 10. Deciso e da decidere

Deciso: un orchestratore; dati solo come logica; costanti di 3.2; smussamento pronto; 15% per lato; soglie provvisorie; default modificabili; risultati versionati; codice vecchio eliminato.

Da decidere:
1. Via libera a installare `torch` (versione solo CPU) in `.venv` e a cominciare.

---

## 11. Rischi

- La sincronia potrebbe non venire nemmeno con β e le costanti libere. Allora si aggiunge un ingrediente alla volta.
- La formula lineare vale solo se la rete è stabile e il rumore piccolo.
- "Inventare finché funziona" adatta il modello a train e validazione: per questo il test si apre una volta sola.
- Un solo dataset: nessuna conclusione su altri laboratori.
- I limiti di letteratura vanno ancora raccolti, con le fonti: non metto numeri a memoria.
