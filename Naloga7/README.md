# Napovedna spletna storitev

## Zagon

V imeniku z datoteko `Dockerfile` izvedite spodnja ukaza.

```bash
docker build -t napovedna-storitev .
docker run --rm -p 8000:8000 napovedna-storitev
```

Interaktivna dokumentacija je na [localhost:8000/docs](http://localhost:8000/docs).

Za lokalni zagon uporabite Python 3.13.

```bash
python -m pip install -r requirements.txt
python -m uvicorn app:app
```

## Obvezni del

| Metoda in pot | Telo zahtevka | Odgovor |
|---|---|---|
| `POST /predict/bike-rentals` | Objekt z izvornimi značilkami, kot so v `examples/rentals.json` | `{"prediction": 281.49}` |
| `POST /predict/shapes` | `{"image_base64": "..."}` z bajti slike, kodiranimi v Base64 | `{"prediction": "circle"}` |
| `POST /predict/bike-stands` | `{"values": [...]}` s 186 vrednostmi od najstarejše do najnovejše | `{"prediction": 12.22}` |

Datum izposoje je v obliki `DD/MM/YYYY`. Manjkajoče rosišče se pošlje kot `null` ali se polje izpusti. Podprte so slike PNG, JPEG, GIF, BMP in WebP do 5 MiB in 4 milijonov slikovnih pik. Veljavni razredi so `circle`, `square` in `triangle`. Neveljavni zahtevki vrnejo HTTP 422.

Vsi modeli in pripadajoči objekti za predobdelavo se naložijo ob zagonu. Zvezek `napovedna_storitev.ipynb` vsebuje izbiro modelov, predobdelavo in izvedene primere zahtevkov.

## Dodatni del

Pri posamezni ali paketni napovedi izposoje lahko parameter `model` nastavite na `mlp` ali `linear`. Privzeta vrednost je `mlp`.

`POST /predict/bike-rentals/batch?model=linear` sprejme objekt s poljem `instances`. Polje vsebuje od 1 do 1000 objektov enake oblike kot telo posameznega zahtevka. Storitev vrne objekt `{"predictions": [...]}` z napovedmi v vrstnem redu vhodnih primerkov.

## Zvezek in ponovno učenje

Za zagon zvezka namestite še `notebook` in `httpx==0.28.1`. Zvezek privzeto uporablja FastAPI TestClient. Če želite preveriti že zagnano storitev, pred zagonom zvezka nastavite spremenljivko okolja `API_URL` na `http://localhost:8000`.

Za ponovno učenje v izvirnem repozitoriju zaženite `python train_rentals.py` in `python train_neural.py`. Skripti prebereta izvorne podatke iz sosednjih imenikov in zapišeta naučene modele v `models/`. Paket vključuje modele in vzorčne vhode za zagon in preverjanje storitve.
