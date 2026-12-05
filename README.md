# Apple Health: SQL, RAG, LangChain ja vektoritietokanta

Ohjelma analysoi Apple Watchin EKG-vientejä ja päivittäisiä terveysmittauksia. Python laskee mittarit ja poikkeamat paikallisesti. Valinnainen paikallinen kielimalli tiivistää tuloksia. RAG-haussa malli saa lisäksi aiheeseen liittyviä paikallisia taustadokumentteja. Ohjelma ei tee diagnooseja.

## Mitä asennetaan?

- **Python 3.10 tai uudempi** sekä projektin Python-paketit (`requirements.txt`).
- **Ollama-sovellus** paikallista kielimallia ja tekstien upotuksia varten. Mallit ladataan kerran `ollama pull` -komennoilla.
- **SQLiteä ei tarvitse asentaa erikseen.** Python sisältää SQLite-ajurin; mittaukset tallentuvat projektikansioon tiedostoon `health.sqlite3`.
- **ChromaDB ei tarvitse omaa palvelinta tai Dockeria.** Python-paketti tallentaa vektori-indeksin paikalliseen `.health_chroma/`-kansioon.

Ollama käsittelee pyynnöt paikallisesti, kun käytät paikallista Ollama-palvelinta. Älä vaihda osoitetta ulkoiseen palveluun, jos haluat pitää käsittelyn omalla koneella.

## Asennus macOS:ssä

Avaa Terminal ja siirry projektikansioon:

```bash
cd "/Users/mikkohapponen/Documents/Tiedostot/Koti/Projektit/LLM and RAG in Apple Health"
```

Luo virtuaaliympäristö ja asenna paketit:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Asenna ja käynnistä Ollama. Lataa ohjelman oletuskielimalli ja upotusmalli:

```bash
ollama pull smollm2:135m-instruct-q2_K
ollama pull nomic-embed-text
```

Varmista, että Ollama-sovellus on käynnissä. Terminalissa voit tarkistaa mallien saatavuuden komennolla `ollama list`.

## Tietojen sijainti ja tuonti

- Lisää Shortcuts-sovelluksella viedyt mittaustiedostot `watch_export/`-kansioon nimillä `ls.txt`, `hrv.txt`, `rl.txt`, `ht.txt` ja `spo.txt`.
- Lisää Apple Health -viennin EKG-CSV-tiedostot kansioon `apple_health_export/electrocardiograms/`.
- EKG-tiedostot analysoidaan suoraan viennistä. Päivittäiset mittaukset tuodaan automaattisesti SQLiteen `cardio`-komennon yhteydessä. Saman päivän uudelleen tuonti päivittää arvon.
- Omat RAG-taustatiedostot voi lisätä `knowledge/`-kansioon `.md`- tai `.txt`-muodossa. Käytä vain aineistoa, jonka haluat indeksoida paikalliseen vektoritietokantaan.

Shortcuts-vientien odotettu rivimuoto on esimerkiksi `5.3.2025 klo 7.45, 62`. Tyhjät tai virheelliset rivit ohitetaan. Ohjelma muodostaa tiedostosta päivittäisen keskiarvon.

## Käyttö

Aina uudessa Terminal-ikkunassa aktivoi ympäristö ja siirry projektikansioon:

```bash
cd "/Users/mikkohapponen/Documents/Tiedostot/Koti/Projektit/LLM and RAG in Apple Health"
source .venv/bin/activate
```

Tarkastele käytettävissä olevia komentoja:

```bash
python health.py --help
python health.py cardio --help
```

Päivittäisten mittausten analyysi ja kielimallin tiivistelmä:

```bash
python health.py cardio
```

EKG-analyysi ja kuvaajat:

```bash
python health.py ecg
```

Analysoi kolme uusinta EKG:tä tulostamatta kuvaajia tai käyttämättä kielimallia:

```bash
python health.py ecg --latest 3 --no-plot --no-llm
```

Rakenna RAG-indeksi `knowledge/`-tiedostoista. Aja tämä uudelleen, kun lisäät tai muokkaat taustatiedostoja:

```bash
python health.py ingest
```

Kysy mittaustuloksista käyttäen RAG-hakua:

```bash
python health.py cardio --rag --question "Mitä näistä viime päivien mittauksista voi päätellä?"
```

Aloita keskustelu RAG-haun kanssa:

```bash
python health.py cardio --rag --chat
```

RAG vaatii ensin `ingest`-komennon. Indeksissä käytetään oletuksena Ollaman `nomic-embed-text`-mallia sekä ohjelman oletuskielimallia vastausten muodostamiseen. Mallin voi vaihtaa `--model`- ja upotusmallin `--embedding-model`-valinnalla; saman upotusmallin pitää olla käytössä sekä indeksoinnissa että haussa.

Muita hyödyllisiä valintoja:

```bash
python health.py cardio --window 7
python health.py cardio --baseline ls=62 --baseline hrv=50
python health.py cardio --no-llm
python health.py cardio --db /polku/omaan/health.sqlite3
```

`--no-llm` näyttää Pythonin laskeman raportin ilman Ollamaa. Tällöin RAG ei ole käytössä. SQLite-tietokantatiedoston voi poistaa, jos haluat aloittaa mittausten tallennuksen alusta; seuraava analyysiajo luo sen uudelleen lähdetiedostoista.

## Miten osat toimivat yhdessä?

1. **SQL / SQLite:** `cardio` tuo päivittäiset numeeriset havainnot SQLite-tauluun ja hakee analyysin aineiston SQL:llä. Tietokanta on tiedosto `health.sqlite3`.
2. **Vector database / Chroma:** `ingest` pilkkoo `knowledge/`-tekstit, laskee niille upotukset paikallisella Ollamalla ja tallentaa ne `.health_chroma/`-hakemistoon.
3. **RAG:** `cardio --rag` hakee kysymystä vastaavat tekstijaksot Chroma-tietokannasta ja antaa ne sekä SQLite-tulokset kielimallille kontekstiksi.
4. **LangChain:** yhdistää haetun kontekstin, promptin ja Ollama-kielimallin kutsun. Ilman `--rag`-valintaa tavallinen mittausraportti toimii edelleen ilman LangChain-hakua.

RAG-konteksti ei muuta Pythonin laskemia mittaustuloksia. Kysymyksiin vastaava malli voi silti erehtyä; tarkista luvut raportista ja pyydä terveyteen liittyvissä huolissa neuvoa terveydenhuollosta.

## Paikalliset tiedostot

```text
health.py                 komentoriviohjelma ja analyysit
rag.py                    Chroma-, LangChain- ja RAG-toiminnot
requirements.txt          Python-riippuvuudet
health.sqlite3            paikallinen mittausten SQLite-tietokanta (luodaan ajossa)
.health_chroma/           paikallinen RAG-vektori-indeksi (luodaan ingest-komennolla)
knowledge/                indeksoitavat Markdown- ja tekstitiedostot
watch_export/             Shortcuts-mittaustiedostot
apple_health_export/      Apple Health -vienti ja EKG-tiedostot
```
