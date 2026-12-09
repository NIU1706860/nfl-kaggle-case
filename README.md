# Predicció de resultats de la NFL - Cas Kaggle (APC UAB 2026)

Projecte d'Aprenentatge Computacional a la UAB sobre la predicció de partits de la NFL abans que comencin, evitant el data leakage temporal i comparant models en igualtat de condicions.

## Pregunta del cas

Podem predir si guanyarà l'equip local (`home_win`) abans del xiulet inicial, i fins a quin punt un model basat només en dades esportives i històriques s'apropa o complementa la informació de les cases d'apostes?

Ho plantegem com una classificació binària on `1` és victòria local i `0` és victòria visitant. Excloem els 92 empats del target, un 0,64% del total, però els mantenim al càlcul cronològic de ratxes i Elo. Per no filtrar informació del futur, separem les dades per temporada abans de començar l'exploració:

- **Train (1966-2020):** 12.859 partits, utilitzats per a tota l'exploració i per a la validació creuada temporal de 5 folds entre 2001 i 2020.
- **Test (2021-2025):** 1.420 partits de l'etapa actual de 17 jornades, reservats per a una sola avaluació final.

## Base de dades

Les dades principals provenen de Kaggle: [NFL Scores and Betting Data (Spreadspoke)](https://www.kaggle.com/datasets/tobycrabtree/nfl-scores-and-betting-data).

A la carpeta `data/` hi ha els fitxers utilitzats:
- `spreadspoke_scores.csv`: 14.371 partits oficials de la NFL entre 1966 i 2025 amb data, equips, marcador, línies d'apostes, estadi i meteorologia.
- `nfl_teams.csv`: taula de franquícies per unificar equips que han canviat de ciutat o nom i assignar conferència i divisió abans i després del 2002.
- `nfl-2026-UTC.csv`: calendari i marcadors externs de la temporada 2026 en curs per fer una validació extra fora del dataset de Kaggle.

## Estructura del repositori

```text
nfl-kaggle-case/
├── data/
│   ├── nfl_teams.csv
│   ├── spreadspoke_scores.csv
│   ├── nfl-2026-UTC.csv
│   └── spreadspoke.R
├── src/
│   ├── __init__.py
│   ├── features.py          # Neteja i càlcul cronològic de variables pre-partit
│   └── evaluation.py        # Pipelines sense leakage, CV temporal, mètriques i gràfiques
├── notebooks/
│   ├── 01_exploration.ipynb         # Introducció, split temporal, missings i correlacions
│   ├── 02_models.ipynb              # Baselines, CV temporal 5-fold, 6 models i selecció final
│   ├── 03_results.ipynb             # Avaluació única al Test 2021-2025, errors i subgrups
│   └── 04_live_2026_validation.ipynb # Prova extra en directe sobre la temporada 2026
├── models/
│   └── cv_results.json      # Resultats de CV i configuració triada abans del test
├── figures/                 # Gràfiques generades pels notebooks
├── requirements.txt         # Llibreries necessàries
└── README.md
```

## Com executar el projecte

Tots els experiments fan servir una llavor fixa (`SEED = 42`) i les dades ja estan incloses a `data/`. Per reproduir els resultats d'extrem a extrem:

1. Clonar el repositori i instal·lar les dependències amb Python 3.10+:
   ```bash
   git clone https://github.com/NIU1706860/nfl-kaggle-case.git
   cd nfl-kaggle-case
   pip install -r requirements.txt
   ```
2. Executar els notebooks en ordre dins de `notebooks/` amb Jupyter Notebook o VS Code:
   - `01_exploration.ipynb`: genera l'anàlisi exploratòria i les figures `01` a `05`.
   - `02_models.ipynb`: executa la validació creuada temporal, genera les figures `06` a `08` i guarda el model triat a `models/cv_results.json`.
   - `03_results.ipynb`: carrega `models/cv_results.json`, avalua una sola vegada al Test 2021-2025 i genera les figures `09` a `12`.
   - `04_live_2026_validation.ipynb`: prova extra sobre la temporada 2026 en directe i simulació de playoffs, generant les figures `13` i `14`.

## Resultats principals

Abans de mirar el conjunt de test, el model guanyador en validació creuada temporal ha estat `LogReg_Core_Temporal`: una Regressió Logística L2 amb `C = 0.2` dins d'un `Pipeline`, sobre les 16 variables principals que combinen Elo, mercat, forma recent i context, donant més pes a les temporades recents (`half_life = 15`). En CV supera la referència directa de Vegas tant en ROC-AUC com en Log-Loss i Brier.

### Validació creuada temporal (2001-2020, 5 folds)

| Model / Referència | Escenari | ROC-AUC | Log-Loss | Brier | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| LogReg_Core_Temporal (C=0.2, half_life=15) | B (Esportiu + Mercat) | 0,7139 | 0,6124 | 0,2121 | 66,41% |
| LogisticRegression (L1, C=0.005) | B (Esportiu + Mercat) | 0,7130 | 0,6160 | 0,2134 | 66,41% |
| VotingEnsemble (LR + HGB + RF) | B (Esportiu + Mercat) | 0,7122 | 0,6145 | 0,2129 | 66,47% |
| MLPClassifier | B (Esportiu + Mercat) | 0,7103 | 0,6163 | 0,2137 | 66,41% |
| RandomForest | B (Esportiu + Mercat) | 0,7098 | 0,6149 | 0,2133 | 66,18% |
| ExtraTrees | B (Esportiu + Mercat) | 0,7091 | 0,6149 | 0,2133 | 66,05% |
| HistGradientBoosting | B (Esportiu + Mercat) | 0,7089 | 0,6156 | 0,2135 | 66,24% |
| KNN | B (Esportiu + Mercat) | 0,7022 | 0,6201 | 0,2154 | 66,05% |
| Baseline mercat (Vegas Spread) | B (Referència) | 0,7133 | 0,6155 | 0,2133 | 66,43% |
| VotingEnsemble (LR + HGB + RF) | A (Només Esportiu) | 0,6903 | 0,6273 | 0,2189 | 64,98% |
| Baseline Elo pre-partit | A (Referència) | 0,6855 | 0,6304 | 0,2203 | 64,66% |
| Baseline Dummy (sempre local) | Estadístic | 0,5000 | 5,9770 | 0,4326 | 56,74% |

### Avaluació única al conjunt de Test (2021-2025, 1.420 partits)

| Sistema | ROC-AUC | PR-AUC | Log-Loss | Brier | Accuracy | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Model final: LogReg_Core_Temporal (Escenari B) | 0,7165 | 0,7590 | 0,6140 | 0,2132 | 66,48% | 0,7112 |
| Baseline mercat (Vegas Spread) | 0,7202 | 0,7546 | 0,6126 | 0,2125 | 66,83% | 0,7144 |
| Model sense apostes: VotingEnsemble (Escenari A) | 0,6876 | 0,7261 | 0,6377 | 0,2236 | 63,31% | 0,6941 |
| Baseline Elo pre-partit | 0,6850 | 0,7229 | 0,6421 | 0,2252 | 63,31% | 0,6926 |
| Baseline Dummy (sempre local) | 0,5000 | 0,5465 | 6,2656 | 0,4535 | 54,65% | 0,7067 |

El model final generalitza sense sobreajustar: puja de 0,7139 en CV a 0,7165 de ROC-AUC al Test, supera Vegas en PR-AUC amb 0,7590 davant 0,7546, i encerta el 88,0% dels 167 partits on supera el 80% de confiança. Quedar pràcticament empatat amb Vegas amb un model entrenat només fins al 2020 confirma que el mercat ja incorpora molt bé la força esportiva i les lesions setmanals. Sense apostes, a l'Escenari A, el `VotingEnsemble` arriba a 0,6876 d'AUC i millora la fórmula Elo sola.

![Comparativa CV temporal](figures/07_cv_model_comparison.png)
![Resultats al Test](figures/09_test_diagnostic_panel.png)

### Prova extra: temporada 2026 en curs

A `04_live_2026_validation.ipynb` tornem a entrenar el model esportiu de l'Escenari A amb tot l'històric 1966-2025, sense tocar hiperparàmetres, i l'avaluem sobre 163 partits reals de la temporada 2026 sense quotes d'apostes. Treu un ROC-AUC de 0,7194, un 63,2% d'encerts davant el 51,5% de dir sempre local, i un 86,4% d'encert en els 44 partits amb confiança d'almenys el 70%. També inclou una simulació Monte Carlo de 10.000 temporades sobre els 108 partits restants i els playoffs, on Buffalo Bills i San Francisco 49ers surten com els principals favorits a la Super Bowl 2026.

![Validació externa 2026](figures/13_live_2026_validation.png)
![Simulació Playoffs i Super Bowl 2026](figures/14_superbowl_2026_simulation.png)

## Declaració d'ús d'IA

Durant el projecte he fet servir Antigravity (Gemini) com a ajuda per programar en Python, sobretot per estructurar el codi, polir les gràfiques i revisar els pipelines de `scikit-learn` i la redacció del README. Totes les decisions del cas, les execucions i l'anàlisi dels resultats les he revisat i validat jo mateix.
