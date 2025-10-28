# Komentar prije odgovora na pitanja

Cilj ovoga zadatka bio mi je napraviti što više mogu s onime što mi je dano (OHLCTV podaci). Shvaćam da postoje puno različitih pristupa pricingu Bitcoina koji se temelje na drugim vanjskim podacima (blockchain podaci, podaci o cijenama dionica/zlata, makro podaci, cijene derivata itd.) no zbog jednostavnosti sam se ograničio na OHLCTV podatke. Glavna logika i razlog iza svega što sam radio nalazi se u jupyter notebooku `main.ipynb` dok se ista ta logika u obliku klase nalazi u `feature_creator.py` i `btc_predictor.py`. FastAPI server je jako jednostavan no radi svoj posao primanja parquet filea s OHLCTV podatcima. Na temelju tih podataka spremljeni "optimalni" XGBoost model predicta log povrate za frekvenciju od 12 sati za svaki red u podacima. Ako Vas zanima predviđanje za "sljedećih" (od zadnjeg trenutka u podacima) 12 sati, pogledajte zadnju vrijednost u listi. Ako nešto ostane nedorečeno u kodu/ovom README dokumentu otvoren sam za dodatna pojašnjenja/pitanja.

## 1. Analiza i priprema

Ovdje je glavni cilj bio rješiti se null vrijednost na elegantan način. Ovaj dataset nije imao puno null vrijednosti u odnosu na ne-null vrijednosti no pošto radimo s vremenskim nizovima, želimo kontinuitet podataka. Analizom sam dokučio da u najgorem slučaju imamo 13 zaredanih null vrijednosti, a rješiti ćemo ih se tako da jednostavno propagiramo podatke iz prijašnjih redova u redove s null vrijednosti, kao da u tim trenutcima nije bilo nikake aktivnosti tržišta. Volume i trades stavimo na 0, a OHCL stavimo na vrijednost Close od retka prije null vrijednosti.

## 2. Odabir feature-a

Odabir značajki: Kako bismo istrenirali što bolji model, moramo odabrati što bolje značajke za opisivanje povrata Bitcoina. Postoji mnogo pristupa baziranih na sentimentu, korelaciji s drugim vrstama imovine poput zlata, podacima s blockchaina ali probati ćemo napraviti što više možemo samo s OHLCTV podacima.

### Vanilla značajke

1. **Značajke bazirane na povratima s i bez laga** - ove značajke su najdirektnije što se tiče stanja cijene bitcoina na tržištu, uzeti ćemo i povrate s zaostajanjem kako bismo uhvatili različite frekvencije ukoliko se na tim frekvencijama događa nešto što model može prepoznati. Koristiti ćemo log povrate zbog lijepog svojstva da su povrati aditivni umjesto multiplikativni.

2. **Značajke bazirane na volumenu** - volumen najčešće potvrđuje određene trendove poput sell-off-a ili naglog hypea.

### Izvedene značajke (tehnički indikatori)

1. **Značajke trenda** - SMA, EMA. Moving average indikatori pokazuju generalni trend gdje se miče cijena bazirano na prosjeku, dok MACD identificira promjene u tim trendovima.

2. **Značajke momentuma** - MACD, RSI. Ove značajke mjere "snagu" kretanja cijene i stanja tržišta (overbought/oversold), vjerojatno nemaju veliku prediktivnu moć no popunjavaju cjelokupnu sliku.

### Značajke generirane drugim modelima (značajke volatilnosti)

1. **GARCH** - prepoznavanje grupiranja volatilnosti
2. **HMM** - identifikaciju režima u vremenskom trenutku (stanje visoke i niske volatilnosti)

Kod značajaka HMM, za najbolji model birao sam onaj s najboljim log-likelihoodom i AIC/BIC metrikama. Ovo je postignuto iterativnim procesom instanciranja s različitim početnim stanjima. Generalno neće biti potrebno micati značajke, jer modeli koje koristimo će automatski pridodati važnost svakoj od značajki.

### 3. Vizualizacija i interpretabilnost

Vizualizacija koju sam radio za HMM značajke služi za potencijalnu interpretabilnost modela i očito model nije savršen. HMM značajke stanja su pod jakim utjecajem šuma i vjerojatno neće imati veliki doprinos XGBoost modelu kasnije. Svejedno ćemo zadržati te značajke.

### 4. Cross-validation

Za cross-validation korišten je TimeSeriesSplit i GridSearchCV na skupu podataka za treniranje (75% podataka). TimeSeriesSplit s 5 foldova funkcionira ovako:

- Fold 1: Treniraj na 20%, validiraj na sljedećem bloku
- Fold 2: Treniraj na 40%, validiraj na sljedećem bloku
- ...
- Fold 5: Treniraj na 100% - zadnji blok, validiraj na zadnjem bloku

Razlog za korištenje ovoga je jer kod krosvalidacije na vremenskim nizovima mora se poštovati vremenski poredak podataka.

## 2. Modeliranje i evaluacija

Koristio sam regresijski model XGBoost i Ridge model (linearna regresija s L2 regularizacijom) za usporedbu.

### Odabir modela strojnog učenja: XGBoost (extreme gradient boosting)

**Kako funkcionira** - gradi decision stabla gdje svako novo stablo pokušava ispraviti grešku prethodnog. Kreće od incijalne pretpostavke (jednostavna predikcija) → izračuna reziduale → izgradi novo stablo trenirano na rezidualima → ponavlja dok ne dosegne određenu dubinu

**Pros:**
- Dokazano dobro funkcionira na financijskim podacima
- Ima ugrađenu regularizaciju
- Daje informaciju o "feature importance"
- Ne treba skaliranje

**Cons:**
- Velik broj hiperparametara koje će sigurno trebati tuneati (grid search)
- Osjetljiv na šum

### Ciljna varijabla

Za ciljnu varijablu koristio sam log-povrat na 12-satnoj frekvenciji. Razlog tome je što ne vjerujem da model može dovoljno dobro predictati cijenu na malim frekvencijama poput 1-satne ili 3-satne frekvencije.

### Metrike evaluacije

Za uspoređivanje modela gledao sam R², MSE train i test seta (za analizu overfita), te MDA metriku (mean directional accuracy) koja procjenjuje koliko dobro model pogađa smjer kretanja povrata (ako već neće dobro pogađati magnitudu), time postižemo više manje istu stvar kao da smo radili klasifikaciju, ali radili smo regresiju.

### Rezultati

Overfit se gleda uspoređivajući testnu i trening grešku, ako je trening greška relativno puno manja od testne, onda vjerojatno dolazi do overfittinga. To se može smanjiti regularizacijom (L1 i L2).

Specifično:
- Train error (XGBoost) = 5.040014903840148e-05
- Train error (Ridge) = istog ranga kao XGBoost
- Test error (Ridge) = 0.0009536094770558879
- Test error (XGBoost) = 0.0008845079700930442

XGBoost ima manji test error, i on je ukupno oko 10x train error, što ukazuje na mali overfit iako su same vrijednost OK za log-povrate.

### On-line predikcija

On-line predikcija bi se postigla periodičnim dodavanjem podataka u dataset i retreniranja modela na novim podacima. Ovo nije dobro raditi pre rijetko no prečesto je opet problematično zbog duže komputacije treniranja i pronalaska optimalnih hiperparametara. **(ovo nije implementirano!)**

## 3. Izgradnja i kontenjerizacija API-ja

1. API prima parquet fileove, iako ovo bi se lako dalo nadograditi da prima i CSV podatke, XLSX i slično.

2. Implementiran je jako jednostavan error handling, ako korisnik unese krive podatke (npr ako ne pošalje OHCLV podatke, ili pošalje file koji nije `.parquet`) server će gracefully baciti HTTP error 400.

3. Svi istrenirani modeli su spremljeni u formatu u kojem se mogu rekonstruirati. HMM i GARCH model za feature engineering je spremljen pomoću pickle librarya, pomoću kojeg se i deserijalizira. XGBoost model je spremljen kao definicija u `xgb_btc_model.json` što je karakteristika librarya xgboost. Loada se korištenjem `load_model` iz librarya.

4. Docker je zgodan jer se korisnik ne mora brinuti o requirementima, lokalnom setupu i pokretanju, nego je sve zgodno spremljeno u kontejner kojega može pokrenuti.

### Pokretanje

**Docker:**

docker build -t btc-predictor .

docker run -p 8000:8000 btc-predictor


**Lokalno:**

Za lokalno pokretanje pokreće se `python3 main.py` nakon instaliravanja requirements iz `requirements.txt` (preporučeno u virtual environmentu pomoću venv ili conda).
