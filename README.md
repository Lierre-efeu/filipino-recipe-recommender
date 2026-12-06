# Filipino Recipe Recommendation System

**A Text-Based Filipino Recipe Recommendation System Using NLP and k-Nearest Neighbors**

## 1. Project Overview

What can you cook with the ingredients you already have? This project addresses that question by developing a text-based recommendation system for Filipino recipes.

Finding recipes through conventional searches can be difficult when users have incomplete ingredient lists, misspellings, or ingredient names expressed in different languages. For example, a user might enter "1 kilo manok, gata, luy-a, sili" instead of "chicken, coconut milk, ginger, and chili pepper." A conventional keyword search may not recognize that these expressions refer to the same ingredients.

To address this, the system combines Natural Language Processing (NLP) and a manually implemented k-Nearest Neighbors (k-NN) recommender. The parser processes ingredient descriptions in English, Filipino (Tagalog), and Bisaya/Cebuano, including mixed-language inputs. The standardized ingredients are then compared with the ingredients of 100 Filipino recipes to produce the five most similar recommendations.

The system also identifies the ingredients users are still missing for each recommended recipe.

## 2. Problem and AI Justification

The problem is to recommend relevant Filipino recipes from a user's available ingredients, even when those ingredients are expressed using different languages, spelling variations, or incomplete lists.

A simple keyword search or exact-match lookup is limited because it depends on matching the user's words with stored ingredient names. It may not adequately handle regional aliases, spelling errors, or partial ingredient overlap.

The project therefore uses two complementary techniques:

- **Natural Language Processing:** Interprets, cleans, and standardizes the user's ingredient descriptions.
- **Pattern Recognition through k-NN:** Compares ingredient combinations using manually implemented similarity calculations and ranks the recipes.

The parser produces standardized ingredients that become the input for the recommendation algorithm. This allows the system to derive recommendations from the user's actual input rather than retrieve a preassigned answer.

## 3. System Design and Methods

### 3.1 Natural Language Processing Parser

The parser processes ingredient descriptions through the following steps:

1. **Text normalization:** Converts input to lowercase and cleans unnecessary characters.
2. **Cleaning:** Removes quantities, measurement units, and preparation-related terms.
3. **Ingredient standardization:** Matches local and alternative ingredient names using a multilingual dictionary.
4. **Spelling correction:** Uses an implemented Levenshtein edit-distance approach to identify possible misspelled ingredient names.
5. **Automatic learning of non-ingredient words:** Uses frequency and contextual rules to identify recurring unknown words that may be measurement units or stop words. Words resembling misspelled ingredients require stronger evidence and may be flagged for review rather than automatically discarded.

The ingredient dictionary contains **975 entries**, representing **865 unique aliases** and **151 standardized ingredient names**. It includes English, Filipino, Bisaya/Cebuano, and selected other Philippine language entries.

### 3.2 k-Nearest Neighbors Recipe Recommender

After parsing, the system represents the user's ingredients and each recipe as numerical vectors. The recipe dataset uses **131 distinct ingredient features**, with each recipe represented as a 131-dimensional vector.

Two similarity measures are implemented manually:

- **Weighted Jaccard Similarity:** Compares ingredient overlap using the minimum and maximum values of the corresponding vector elements.
- **Cosine Similarity:** Measures similarity between ingredient vectors using their dot product and magnitudes.

Common pantry ingredients receive a weight of **0.3**, while other ingredients receive a weight of **1.0**. This reduces the influence of frequently available ingredients when ranking recipes.

The system sorts recipes by their similarity scores and returns the top five recommendations. It also identifies the ingredients present in each recommended recipe but absent from the user's input.

### 3.3 Integration

The parser and recommender work as one process:

**User input → NLP parser → Standardized ingredients → Ingredient vectors → Similarity calculation → Top-five recipes and missing ingredients**

This integration allows the system to process multilingual ingredient descriptions before generating recommendations based on ingredient similarity.

## 4. Repository Structure

The GitHub repository is organized as follows:

```text
filipino-recipe-recommender/
│
├── data/
│   ├── DS170_recipes_100.csv
│   ├── ingredient_dictionary.csv
│   ├── learned_noise_words.csv
│   └── parser_test_100.csv
│
├── notebooks/
│   └── KNN_+_nlp_parser_final.ipynb
│
├── .gitignore
└── README.md
```

The `notebooks/` directory contains the main project implementation, including the NLP parser, manually implemented k-NN recommender, demonstrations, and evaluation procedures. The `data/` directory contains the recipe dataset, ingredient dictionary, parser test phrases, and learned-word records.

The notebook is the primary executable implementation. The project does not depend on separate Python modules in a `src/` directory.

## 5. Dataset

The project uses a collection of **100 Filipino recipes** and a multilingual ingredient dictionary.

| File | Description |
|---|---|
| `DS170_recipes_100.csv` | Contains 100 Filipino recipes, including dish names, ingredients, dish types, regions, and source information. |
| `ingredient_dictionary.csv` | Contains 975 dictionary entries with multilingual ingredient aliases and their corresponding standardized names. |
| `parser_test_100.csv` | Contains 100 multilingual test phrases and their expected ingredient labels. |
| `learned_noise_words.csv` | Stores words identified by the parser's automatic learning mechanism, including their status and occurrence information. |

The recipe dataset covers **12 dish types** and includes recipes from different Philippine regions:

| Regional classification | Number of recipes |
|---|---:|
| Nationwide | 43 |
| Luzon | 33 |
| Visayas | 18 |
| Mindanao | 6 |
| **Total** | **100** |

The ingredient dictionary contains 865 unique aliases mapped to 151 standardized ingredient names. After recipe ingredient standardization, the recommender uses 131 distinct ingredient features.

## 6. Technologies and Implementation

- **Python:** Main programming language.
- **Google Colab:** Primary development and execution environment.
- **Pandas:** Dataset loading, processing, and tabular output.
- **NumPy:** Supporting numerical operations.
- **Matplotlib and Seaborn:** Visualization of evaluation results.
- **Scikit-learn:** Used for generating the dish-type confusion matrix.
- **Regular expressions and Python string operations:** Text cleaning and preprocessing.

The core ingredient parsing, edit-distance correction, Jaccard similarity, cosine similarity, and recipe-ranking procedures are implemented in Python. A pre-built k-NN model is not used.

## 7. How to Run the Project

The primary implementation is available in the Google Colab notebook:

`notebooks/KNN_+_nlp_parser_final.ipynb`

### Requirements

- A Google account
- Internet access
- Google Colab
- A downloaded ZIP copy of the project repository from GitHub

### Setup Instructions

1. Open the project's GitHub repository.
2. Download the repository as a ZIP file.
3. Open Google Colab and upload the downloaded ZIP file to the Colab environment.
4. Extract the ZIP file into `/content/`.
5. Open or upload `KNN_+_nlp_parser_final.ipynb` from the repository's `notebooks/` folder.
6. Confirm that the extracted project contains the four required CSV files inside its `data/` folder.
7. Set the project and data directories in the notebook as follows:

```python
import os

PROJECT_DIR = "/content/filipino-recipe-recommender-main"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
```

8. Run the notebook cells in their intended order, beginning with project directory configuration and dataset loading.
9. Continue through the parser, recommendation, and evaluation sections.
10. Run the final interactive recommender section to enter ingredients and view recipe recommendations.

**Important:** The notebook expects the extracted repository to be located at `/content/filipino-recipe-recommender-main`, with the datasets inside its `data/` directory. If the extracted folder has a different name or location, update `PROJECT_DIR` accordingly.

### Reproducing the Evaluation

The notebook includes separate evaluation procedures for the NLP parser and the recipe recommender.

- The parser evaluation uses `parser_test_100.csv` to compare recognized ingredients against expected ingredient labels.
- The recommender evaluation generates 50 simulated ingredient queries from the recipe dataset using a fixed random seed of 42.
- The recommender is evaluated using Jaccard and cosine similarity and compared with an exact-match baseline.

For consistent results, use the same dataset files and the original supplied `learned_noise_words.csv` state. The parser's learning mechanism updates this file, so its contents can change after additional learning or demonstration runs. For a clean reproduction, restore the original supplied file before repeating the evaluation and follow the notebook's intended execution order.

## 8. Evaluation and Results

The project evaluates the two main components separately because they perform different tasks.

### 8.1 NLP Parser Evaluation

The parser was evaluated using **100 synthetic multilingual test phrases** covering six categories:

| Test category | Number of phrases | Exact matches |
|---|---:|---:|
| English | 20 | 19 (95%) |
| Filipino | 20 | 19 (95%) |
| Bisaya/Cebuano | 20 | 19 (95%) |
| Mixed English-Filipino | 15 | 15 (100%) |
| Mixed English-Bisaya | 15 | 15 (100%) |
| Ambiguous or challenging inputs | 10 | 8 (80%) |
| **Total** | **100** | **95 (95%)** |

The expected ingredient labels were reviewed and standardized for comparison with the parser's predictions.

| Metric | Result |
|---|---:|
| True Positives | 313 |
| False Positives | 2 |
| False Negatives | 3 |
| Precision | 99.4% |
| Recall | 99.1% |
| F1-score | 99.2% |
| Exact Phrase Matches | 95/100 (95%) |

The parser achieved an F1-score of **99.2%**. Its five mismatches involved three missed instances of the general term "noodles," one fuzzy-matching error involving "better" and "butter," and one context-dependent interpretation of "sabaw."

These results indicate strong performance on the tested phrases, although the synthetic nature of the test set means actual user performance may differ.

### 8.2 Recipe Recommender Evaluation

The recommender was tested using **50 simulated ingredient queries**. Each target recipe was selected from the dataset, and approximately half of its standardized ingredients were retained to represent a user who has only some of the ingredients.

The results were compared with an exact-match baseline, which returns recipes containing all the ingredients in the query without similarity-based ranking.

| Method | Hit Rate@5 | Precision@5 | Queries with no results |
|---|---:|---:|---:|
| Jaccard Similarity | 1.00 (50/50) | 0.400 | 0 |
| Cosine Similarity | 0.98 (49/50) | 0.392 | 0 |
| Exact-Match Baseline | 0.94 (47/50) | 0.236 | 0 |

Jaccard similarity retrieved all 50 target recipes within the top five recommendations, while cosine similarity retrieved 49. Both similarity measures performed slightly better than the exact-match baseline in this experiment.

The baseline returned an average of **1.78 recipes per query**, while the k-NN recommender consistently returned five ranked recommendations.

The baseline's relatively high Hit Rate@5 should be interpreted cautiously because each simulated query was created from a subset of its target recipe's ingredients. This meant the target recipe was eligible for exact matching. The baseline also selected matches according to dataset order rather than similarity.

### 8.3 Dish-Type Evaluation

The top-ranked recommendation was compared with the target recipe's dish type. Both Jaccard and cosine similarity achieved **92% top-one dish-type accuracy**, correctly matching 46 out of 50 queries.

| True dish type | Predicted top-one dish type |
|---|---|
| Braise | Seafood |
| Soup | Seafood |
| Fried | Egg dish |
| Rice meal | Kinilaw |

The four mismatches suggest that ingredient similarity alone may not always distinguish dishes with overlapping ingredients or different cooking methods. Results should also be interpreted cautiously because each dish type had only three to seven test queries.

## 9. Demonstration Cases

The system demonstrates behavior derived from parsing and similarity calculations rather than retrieving fixed answers.

1. **Multilingual recognition:** Equivalent English, Filipino, and Bisaya ingredient inputs are standardized and produce consistent recommendations.
2. **Partial ingredient matching:** The system ranks recipes based on the ingredients available to the user, even when the user does not have the complete ingredient list.
3. **Spelling correction:** Inputs such as `mannok` and `lwya` can be recognized as chicken and ginger, respectively.
4. **Missing ingredient identification:** The system displays which ingredients are still needed for each recommended recipe.
5. **Automatic learning:** Repeated unfamiliar words can be classified as units or stop words using the parser's frequency and contextual rules.

For example, the Bisaya input "1 kilo manok, gata, luy-a, sili" is standardized into chicken, coconut milk, ginger, and chili pepper. Equivalent English, Filipino, and Bisaya inputs produced identical recommendations and scores in the tested example.

## 10. Failure Analysis

The evaluation identified several limitations in the current implementation.

**Missing vocabulary:** The parser failed to recognize the general term "noodles" because the dictionary contains specific entries such as "rice noodles" and "egg noodles" but not the general term.

**Fuzzy-matching error:** The word "better" was incorrectly matched to "butter" because the two words are sufficiently similar under the edit-distance approach.

**Context-dependent interpretation:** The word "sabaw" was interpreted as "broth" even when it described a dish rather than an ingredient.

**Dish-type overlap:** Some recipes share ingredients despite belonging to different dish types. This makes it difficult to distinguish cooking methods or categories using ingredient similarity alone.

**Baseline limitations:** Although the exact-match baseline achieved a Hit Rate@5 of 0.94, it had a lower Precision@5 of 0.236. It returned an average of only 1.78 recipes per query and selected matches according to dataset order rather than similarity.

These errors show that system performance depends not only on similarity calculations but also on dictionary coverage and the parser's ability to interpret ingredient expressions.

## 11. Limitations and Societal Considerations

The system currently covers only 100 recipes, which cannot represent the full diversity of Filipino cuisine. Its regional distribution is uneven, with only six Mindanao recipes compared with 33 from Luzon and 18 from the Visayas. As a result, recommendations may give greater visibility to dishes from more represented regions.

Although the ingredient dictionary contains 865 unique aliases across several Philippine languages, its coverage is uneven. Tagalog and Cebuano/Bisaya have more entries, while languages such as Tausug, Maranao, Manobo, and Yakan have fewer. Users whose local vocabulary is underrepresented may experience lower recognition accuracy or receive less relevant recommendations.

The evaluation also has limitations. The parser was tested using 100 synthetic AI-assisted phrases, and the expected ingredient labels were standardized for comparison. The recommender's 50 test queries were simulated from existing recipes and used standardized ingredients, meaning the recommender evaluation does not directly measure how well the parser handles real-world multilingual inputs.

These limitations matter because food is closely connected to regional identity, language, and local cooking practices. Underrepresented languages and regional cuisines may be less visible in the system's recommendations, not because they are less valuable, but because they are less documented in its data.

There are also practical risks involving food allergies and dietary or religious restrictions. For example, a fuzzy-matching error or an unflagged allergen could lead to an unsafe or inappropriate meal choice. Future versions should therefore consider explicit allergen and dietary filters alongside expanded regional coverage, improved language representation, and validation with actual users.

## 12. Project Team

**Developed by:**

- Jade Lyn M. Roco
- Ivy G. Ringcunada

**Course:** DS 170 – Final Project  
**Institution:** University of the Philippines Mindanao

## 13. Acknowledgment and AI Use

AI tools were used as supporting resources during selected stages of development, including brainstorming, debugging, reviewing implementation issues, and assisting with the preparation of test phrases and documentation. The team reviewed and validated the relevant outputs and remains responsible for the final implementation and evaluation.

The detailed AI-use statement and individual contribution log are submitted separately as required by the course.
