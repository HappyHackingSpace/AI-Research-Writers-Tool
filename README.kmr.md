# AI Research Writers Tool

[English](README.md) · Kurmancî

Ev proje çêkerekî gotarên teknîkî ye ku bi AI dixebite û gotarên ArXivê wekî bingeha zanînê bi kar tîne. Pergal ji du pêkhateyên sereke pêk tê:

1. **arxivdatabase.py**: Skrîptek ji bo anîn û hilanîna gotarên ArXivê di databaseke vektorî de
2. **arxivapp.py**: Sepaneke webê ya Streamlit ku li gorî queryên bikarhêner gotarên teknîkî çêdike

## Taybetmendî

- Bi hezaran gotarên ArXivê ji gelek kategoriyên zanistên kompîturê tîne
- Gotaran bi embeddingan di databaseke vektorî ya Chroma de hiltîne
- Ji bo çêkirina gotarên teknîkî navrûyeke webê ya bikarhêner-dost pêşkêş dike
- Li gorî mijara bikarhêner gotarên lêkolînê yên têkildar dibîne
- Gotarên akademîk ên bi avahî û bi çavkanîdayîna rast çêdike

## Pêdivî

- Python 3.8+
- Keya APIyê ya OpenAI
- Girêdana înternetê (ji bo anîna daneyên ArXivê)

## Sazkirin

1. Depoyê clone bike:
```bash
git clone https://github.com/HappyHackingSpace/AI-Research-Writers-Tool.git
cd AI-Research-Writers-Tool
```

2. Girêdayiyan saz bike:
```bash
pip install -r requirements.txt
```

3. Di koka projeyê de pelekî `.env` biafirîne û keya APIyê ya OpenAI ya xwe lê zêde bike:
```
OPENAI_API_KEY=your_api_key_here
```

## Bikaranîn

### Gav 1: Databasea vektorî ava bike

Skrîpta avakirina databaseê bixebitîne da ku gotarên ArXivê bîne û databasea vektorî biafirîne:

```bash
python arxivdatabase.py
```

Li gorî hejmara gotarên ku tu tînî (pêşdanasîn 5000 e), dibe ku ev pêvajo çend saetan bidome.

> **Not**: Tu dikarî guherbara `num_papers` di skrîptê de eyar bikî da ku hejmara gotarên ku ji bo her kategoriyê têne anîn biguherînî.

### Gav 2: Sepana webê bide destpêkirin

Piştî avakirina databaseê, sepana Streamlit bixebitîne:

```bash
streamlit run arxivapp.py
```

Navrûya webê dê di geroka te de vebe. Di qada nivîsê de mijarekê binivîse û li ser "Generate Article" bitikîne da ku li gorî gotarên ArXivê yên têkildar gotareke teknîkî biafirînî.

## Çawa dixebite

### arxivdatabase.py

1. Gotaran ji gelek kategoriyên zanistên kompîturê ji ArXivê tîne
2. Sernav, nivîskar, kurte û metadataya din derdixe
3. Nivîsê li perçeyên guncav ji bo embeddingê parve dike
4. Bi modela text-embedding-3-small a OpenAI embeddingan çêdike
5. Belgeyên bi embedding di databaseke vektorî ya Chroma de hiltîne

### arxivapp.py

1. Bi rêya navrûya Streamlit mijarekê ji bikarhêner digire
2. Di databasea vektorî de li gotarên lêkolînê yên têkildar digere
3. Destûrê dide bikarhêner ku hejmara referansên ku dê werin bikaranîn hilbijêre
4. Bi modela GPT-4o ya OpenAI gotareke akademîk a bi avahî çêdike
5. Gotara çêkirî bi formata rast nîşan dide

## Mîheng

Tu dikarî van parametreyan di skrîptan de biguherînî:

- `num_papers`: Hejmara gotarên ku ji bo her kategoriyê têne anîn (pêşdanasîn: 5000)
- `results_article`: Hejmara herî zêde ya encaman ji bo her daxwaza APIya ArXivê (pêşdanasîn: 200)
- `batch_size`: Hejmara belgeyên ku di her komê de li databasea vektorî têne zêdekirin (pêşdanasîn: 5000)
- `chunk_size`: Mezinahiya perçeyên nivîsê ji bo embeddingê (pêşdanasîn: 2000)
- `chunk_overlap`: Hevpariya di navbera perçeyên li pey hev de (pêşdanasîn: 100)
- `model`: Modela LLMê ya ji bo çêkirinê tê bikaranîn (pêşdanasîn: "gpt-4o")
- `temperature`: Parametreya afirîneriyê ji bo LLMê (pêşdanasîn: 0.4)

## Sînor

- APIya ArXivê sînorên rêjeyê hene, ji ber vê yekê pêvajoya anînê navberên rawestanê dihewîne
- Çêkirina gotaran ji bo mijarên pir taybet dibe ku naverokeke kêmtir têkildar bide
- Kalîteya gotarên çêkirî bi hebûna gotarên têkildar di databaseê de ve girêdayî ye

## Lîsans

Ev proje di bin MIT License de lîsanskirî ye, ji bo hûrgiliyan li pelê LICENSE binêre.
