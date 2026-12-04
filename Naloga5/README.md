# Napovedovanje razpoložljivosti kolesarskih stojal (MBajk) z rekurentnimi nevronskimi mrežami

V zvezku [mbajk_rnn.ipynb](mbajk_rnn.ipynb) je implementiran celoten postopek priprave časovnih vrst, gradnje, učenja in vrednotenja rekurentnih nevronskih mrež (**SimpleRNN**, **GRU**, **LSTM**) na podatkovni zbirki `mbajk.csv` (27.669 meritev, 10 stolpcev).

---

## 1. Kaj je bilo narejeno in kako

1. **Obdelava in kronološka delitev podatkov**
   - Podatki so pretvorjeni v časovni tip (`datetime`) in urejeni kronološko. Podvojenih časovnih oznak ni (`0`), najpogostejši razmik med meritvami je približno 10 minut.
   - Zadnjih **1.302** meritev je rezerviranih za **testno množico**, zadnjih **20 %** preostalih podatkov (**5.273** meritev) za **validacijsko množico**, preostalih **21.094** meritev pa za **učno množico**.
   - Vse vrednosti so normalizirane z `MinMaxScaler` na interval `[0, 1]`, pri čemer se minimum in maksimum izračunata **izključno na učni množici**.

2. **Priprava zaporedij z drsečim oknom (Sliding Window)**
   - Časovna vrsta je pretvorjena v zaporedja dolžine **186** korakov s pomikom **1**. Vsak vhodni primerek `X` vsebuje 186 zaporednih preteklih meritev, ciljna vrednost `y` pa predstavlja vrednost `available_bike_stands` v naslednjem koraku.
   - Dimenzije:
     - Univariatni pristop: `X_train: (20908, 186, 1)`, `X_val: (5273, 186, 1)`, `X_test: (1302, 186, 1)`.
     - Multivariatni pristop: `X_train_m: (20908, 186, 5)`, `X_val_m: (5273, 186, 5)`, `X_test_m: (1302, 186, 5)`.
   - Prva okna validacijske in testne množice kot kontekst uporabljajo zadnje meritve predhodnega obdobja, vse ciljne vrednosti `y` pa pripadajo izključno ustrezni množici.

3. **Arhitekture modelov**
   - Vsi modeli imajo enako strukturo: vhodni sloj `Input(shape=(186, n_značilk))`, dva rekurentna sloja po `32` enot (prvi z `return_sequences=True`), polno povezan sloj `Dense(16, activation="relu")` in izhodni sloj `Dense(1, activation="linear")`.
   - Zgrajeni in primerjani so trije tipi celic: `SimpleRNN`, `GRU` in `LSTM`.

4. **Učenje in zgodnje ustavljanje**
   - Optimizator **Adam** (privzete nastavitve), funkcija izgube **MSE**, `batch_size=128`, največ **50 epoh** in `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`.

5. **Multivariatna razširitev in imputacija**
   - Poleg `available_bike_stands` so vključene še štiri vremenske spremenljivke: `apparent_temperature`, `dew_point`, `precipitation_probability` in `surface_pressure`.
   - Manjkajoče vrednosti (4.315 primerov samo pri `precipitation_probability`) so zapolnjene z modelom `RandomForestRegressor`, naučenim izključno na učnih podatkih iz sočasnih štirih spremenljivk brez uporabe prihodnjih meritev.

---

## 2. Razlaga uporabljenih pojmov in teorije

### Časovna vrsta in drseče okno (Sliding Window)
Nevronske mreže za zaporedja pričakujejo 3D vhod oblike `(število_primerkov, časovni_koraki, število_značilk)`. Z drsečim oknom dolžine 186 vsak časovni trenutek $t$ opišemo s preteklimi 186 meritvami $[t-186, \dots, t-1]$, mreža pa se uči napovedati vrednost v trenutku $t$.

### Uhajanje podatkov (Data Leakage)
Do uhajanja podatkov pride, kadar model med učenjem ali predobdelavo posredno vidi informacije iz validacijske, testne množice ali prihodnosti. Zato sta tako `MinMaxScaler` kot `RandomForestRegressor` naučena **samo na učni množici**, dobljena pravila pa se nato le uporabijo (`transform` / `predict`) na validacijskih in testnih podatkih.

### Normalizacija (`MinMaxScaler`)
`MinMaxScaler` preslika vsako značilko na interval $[0, 1]$ po formuli:
$$x_{\text{norm}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$
To zagotovi, da imajo vse spremenljivke enako merilo (npr. zračni tlak okoli `1015 hPa` ne prevlada nad številom stojal `0–22`) ter da aktivacijske funkcije v RNN delujejo v stabilnem območju brez eksplodirajočih gradientov. Pred izračunom končnih metrik napovedi pretvorimo nazaj v prvotno enoto (število stojal) z `inverse_transform`.

### Rekurentne nevronske mreže: SimpleRNN, GRU in LSTM
- **SimpleRNN** v vsakem časovnem koraku posodobi skrito stanje $h_t = \tanh(W_x x_t + W_h h_{t-1} + b)$. Ker je preprost, ima najmanj parametrov (`3.713`), vendar pri daljših zaporedjih trpi za **problemom izginjajočega gradienta** (težko si zapomni oddaljene odvisnosti).
- **LSTM (Long Short-Term Memory)** poleg skritega stanja vzdržuje še celično stanje (dolgoročni spomin) in uporablja tri vrata (**forget**, **input**, **output**), s katerimi selektivno pozablja stare informacije in shranjuje nove. Zaradi več matrik uteži ima največ parametrov (`13.217`).
- **GRU (Gated Recurrent Unit)** je poenostavljena različica LSTM z dvema vratoma (**update** in **reset**) ter brez ločenega celičnega stanja. Z `10.241` parametri pogosto doseže podobno natančnost kot LSTM z nekoliko manjšo računsko zahtevnostjo.
- **`return_sequences=True`**: prvi rekurentni sloj vrne izhod za vsak časovni korak (`(batch, 186, 32)`), da lahko drugi rekurentni sloj obdela celotno zaporedje; drugi sloj vrne le zadnji časovni korak (`(batch, 32)`), ki gre v `Dense` sloja.
- **`Dense(1, activation="linear")`**: ker gre za regresijski problem (napoved zvezne številke), zadnji sloj nima nelinearne omejitve.

### Optimizator Adam in hitrost učenja (Learning Rate)
- **Hitrost učenja (Learning Rate, $\eta$)**: določa velikost koraka, s katerim se uteži mreže popravljajo v smeri nasprotni gradientu funkcije izgube. Prevelika hitrost povzroča nihanja in nestabilno konvergenco, premajhna pa zelo počasno učenje.
- **Adam (Adaptive Moment Estimation)**: eden najbolj razširjenih optimizatorjev pri učenju nevronskih mrež. Združuje dve ideji:
  1. **Momentum** (drseče povprečje preteklih gradientov – pospeši učenje v stalnih smereh in zmanjša nihanje).
  2. **RMSProp** (drseče povprečje kvadratov gradientov – prilagaja efektivno hitrost učenja za vsako utež posebej glede na velikost njenih gradientov).
- Privzeta hitrost učenja v Kerasu za Adam je `0.001`, kar se v praksi zelo dobro obnese brez ročnega uglaševanja.

### Epoha, `batch_size`, MSE in `EarlyStopping`
- **Epoha**: en celoten prehod skozi vse učne primerke.
- **`batch_size=128`**: uteži se ne posodobijo po vsakem posameznem primerku, temveč po skupini 128 primerkov, kar pospeši učenje in stabilizira oceno gradienta.
- **MSE (Mean Squared Error)** kot funkcija izgube meri povprečni kvadrat razlike med napovedjo in dejansko vrednostjo ter močneje kaznuje večje napake.
- **`EarlyStopping`**: spremlja validacijsko izgubo (`val_loss`). Če se ta ne izboljša `patience=5` zaporednih epoh, učenje prekine in z `restore_best_weights=True` povrne uteži iz epohe z najnižjo validacijsko izgubo. Tako preprečimo **preprileganje (overfitting)** – pojav, ko bi se mreža začela učiti šuma učne množice na račun slabše posplošitve.

### Imputacija z `RandomForestRegressor`
`RandomForestRegressor` je ansambelski model, sestavljen iz več odločitvenih dreves (v našem primeru `50`), naučenih na naključnih podvzorcih podatkov. Končna napoved je povprečje napovedi vseh dreves. Ker dobro zajame nelinearne odvisnosti med temperaturo, rosiščem, zračnim tlakom, zasedenostjo stojal in verjetnostjo padavin, je primeren za zapolnjevanje manjkajočih vrednosti `precipitation_probability`.

### Regresijske metrike
- **MAE (Mean Absolute Error)**: povprečna absolutna napaka v številu stojal (neposredno pove, za koliko stojal se model v povprečju zmoti).
- **MSE (Mean Squared Error)**: povprečna kvadratna napaka (močneje kaznuje večje odklone).
- **$R^2$ (koeficient determinacije)**: delež variance ciljne spremenljivke, ki ga model pojasni (vrednost bližje `1.0` pomeni boljše prileganje).
- **EVS (Explained Variance Score)**: podobno kot $R^2$ meri pojasnjeno varianco napovedi, vendar ni občutljiv na konstantni sistematični zamik povprečja.

---

## 3. Povzetek rezultatov

| Pristop | Model | Najboljša epoha | MAE | MSE | $R^2$ | EVS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Univariatni | SimpleRNN | 14 | 1.1576 | 2.6884 | 0.9506 | 0.9506 |
| Univariatni | **GRU** | 49 | 1.1767 | **2.6444** | **0.9514** | **0.9515** |
| Univariatni | LSTM | 30 | 1.1675 | 2.6727 | 0.9509 | 0.9509 |
| Multivariatni | SimpleRNN | 26 | 1.4161 | 3.5118 | 0.9355 | 0.9373 |
| Multivariatni | GRU | 14 | 1.3074 | 3.0054 | 0.9448 | 0.9468 |
| Multivariatni | **LSTM** | 50 | 1.1927 | 2.6857 | 0.9507 | 0.9507 |

Vsi univariatni modeli dosegajo zelo visoko natančnost ($R^2 \approx 0.951$). Dodajanje vremenskih značilk v multivariatnem pristopu ni izboljšalo enokoračne napovedi (zaradi večje dimenzionalnosti vhoda in vpliva imputacije ter skupnega skaliranja), pri čemer se je z večdimenzionalnim vhodom najbolje spopadel model **LSTM**.
