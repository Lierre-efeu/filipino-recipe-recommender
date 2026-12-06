# Filipino Recipe Recommendation System

**A Text-Based Filipino Recipe Recommendation System Using NLP and k-Nearest Neighbors**

## 1. Project Overview

What can you cook with the ingredients you already have? This project addresses that question by developing a text-based recommendation system for Filipino recipes.

Finding recipes through conventional searches can be difficult when users have incomplete ingredient lists, misspellings, or ingredient names expressed in different languages. For example, a user might enter "1 kilo manok, gata, luy-a, sili" instead of "chicken, coconut milk, ginger, and chili pepper." A conventional keyword search may not recognize that these expressions refer to the same ingredients.

To address this, the system combines Natural Language Processing (NLP) and Pattern Recognition. Its NLP parser processes ingredient descriptions in English, Filipino (Tagalog), and Bisaya/Cebuano, including mixed-language inputs. The standardized ingredients are then passed to a manually implemented k-Nearest Neighbors (k-NN) recommender, which compares them with the ingredients of 100 Filipino recipes and returns the five most similar dishes.

The system also identifies the ingredients that users are still missing for each recommended recipe.

## 2. Problem and AI Justification

The problem is to recommend relevant Filipino recipes from a user's available ingredients, even when those ingredients are expressed using different languages, spelling variations, or incomplete lists.

A simple keyword search or exact-match lookup would be limited because it generally depends on matching the user's words with stored ingredient names. It would not adequately handle regional aliases, spelling errors, or partial ingredient overlap.

The project therefore uses two complementary techniques:

- **Natural Language Processing:** Interprets, cleans, and standardizes the user's ingredient descriptions.
- **Pattern Recognition:** Uses manually implemented k-NN similarity calculations to compare ingredient combinations and rank recipes.

The two components are integrated: the parser produces standardized ingredients, which become the input for the recommendation algorithm. This allows the system to derive recommendations from the user's input rather than simply retrieve a preassigned answer.

## 3. System Design and Methods

### 3.1 Natural Language Processing Parser

The parser processes ingredient descriptions through the following steps:

1. **Text normalization:** Converts input to lowercase and cleans unnecessary characters.
2. **Cleaning:** Removes quantities, measurement units, and preparation-related terms.
3. **Ingredient standardization:** Matches local and alternative ingredient names using a multilingual dictionary.
4. **Spelling correction:** Uses an implemented edit-distance approach to identify possible misspelled ingredient names.
5. **Automatic learning of non-ingredient words:** Uses frequency and contextual rules to identify recurring unknown words that may be units or stop words. Words that resemble actual ingredients are placed in a review list rather than automatically discarded.

The ingredient dictionary contains 975 entries, representing 865 unique aliases and 151 standardized ingredient names. It includes English, Filipino, Bisaya/Cebuano, and selected other Philippine language entries.

### 3.2 k-Nearest Neighbors Recipe Recommender

After parsing, the system represents the user's ingredients and each recipe as numerical vectors. It then calculates similarity scores between the input and all recipes.

Two similarity measures are implemented manually:

- **Jaccard Similarity:** Compares the overlap between ingredient vectors using the minimum and maximum values.
- **Cosine Similarity:** Measures the similarity between ingredient vectors using their dot product and magnitudes.

Common pantry ingredients receive a lower weight of 0.3, while other ingredients receive a weight of 1.0. This reduces the influence of frequently available ingredients when ranking recipes.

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

The notebook is the primary executable implementation of the project. The system does not depend on separate Python modules in a `src/` directory.

## 5. Dataset

The project uses a collection of 100 Filipino recipes and a multilingual ingredient dictionary.

| File | Description |
|---|---|
| `DS170_recipes_100.csv` | Contains 100 Filipino recipes, including dish names, ingredients, dish types, regions, and source information. |
| `ingredient_dictionary.csv` | Contains multilingual ingredient aliases and their corresponding standardized names. |
| `parser_test_100.csv` | Contains 100 multilingual test phrases and their expected ingredient labels. |
| `learned_noise_words.csv` | Stores words identified by the parser's automatic learning mechanism, including their status and occurrence information. |

The recipe dataset covers 12 dish types and includes recipes from different Philippine regions. Its regional distribution is not uniform: 43 recipes are categorized as Nationwide, 33 as Luzon, 18 as Visayas, and 6 as Mindanao.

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
- The project repository ZIP file

### Setup Instructions

1. Download the project repository from GitHub as a ZIP file.
2. Open Google Colab and upload the downloaded ZIP file to the Colab environment.
3. Extract the ZIP file into `/content/`.
4. Open or upload `KNN_+_nlp_parser_final.ipynb` from the repository's `notebooks/` folder.
5. Confirm that the extracted project contains the four required CSV files inside its `data/` folder.
6. Set the project and data directories in the notebook as follows:

```python
import os

PROJECT_DIR = "/content/filipino-recipe-recommender-main"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
```

7. Run the notebook cells in their intended order, beginning with project directory configuration and dataset loading.
8. Continue through the parser, recommendation, and evaluation sections.
9. Run the final interactive recommender section to enter ingredients and view recipe recommendations.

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

The parser was evaluated using 100 AI-assisted multilingual test phrases covering English, Filipino, Bisaya/Cebuano, mixed English-Filipino, mixed English-Bisaya, and ambiguous or challenging inputs.

The expected ingredient labels were reviewed and standardized for comparison with the parser's predictions.

| Metric | Result |
|---|---:|
| True Positives | 313 |
| False Positives | 2 |
| False Negatives | 3 |
| Precision | 99.4% |
| Recall | 99.1% |
| F1-score | 99.2% |
| Exact Phrase Matches | 95/100 |

The parser achieved an F1-score of 99.2%. Most mismatches involved missing vocabulary or ambiguous terms rather than a particular language category.

### 8.2 Recipe Recommender Evaluation

The recommender was tested using 50 simulated ingredient queries. The target recipe was selected from the dataset, and approximately half of its standardized ingredients were retained to represent a user who has only some of the ingredients.

The results were compared with an exact-match baseline, which returns recipes containing all the ingredients in the query without similarity-based ranking.

| Method | Hit Rate@5 | Precision@5 |
|---|---:|---:|
| Jaccard Similarity | 1.00 | 0.400 |
| Cosine Similarity | 0.98 | 0.392 |
| Exact-Match Baseline | 0.94 | 0.236 |

Jaccard similarity retrieved all 50 target recipes within the top five recommendations, while cosine similarity retrieved 49. Both similarity measures performed slightly better than the exact-match baseline in this experiment.

The baseline returned an average of 1.78 recipes per query, while the k-NN recommender consistently returned five ranked recommendations.

### 8.3 Dish-Type Evaluation

The top-ranked recommendation was also compared with the target recipe's dish type. Both Jaccard and cosine similarity achieved 92% top-one dish-type accuracy, correctly matching 46 out of 50 queries.

The four mismatches involved braise predicted as seafood, soup as seafood, fried as egg dish, and rice meal as kinilaw. These errors suggest that ingredient similarity alone may not always distinguish dishes with overlapping ingredients or different cooking methods.

## 9. Demonstration Cases

The system can demonstrate behavior derived from parsing and similarity calculations rather than retrieving fixed answers.

1. **Multilingual recognition:** Equivalent English, Filipino, and Bisaya ingredient inputs are standardized and produce consistent recommendations.
2. **Partial ingredient matching:** The system ranks recipes based on the ingredients available to the user, even when the user does not have the complete ingredient list.
3. **Spelling correction:** Inputs such as `mannok` and `lwya` can be recognized as chicken and ginger, respectively.
4. **Missing ingredient identification:** The system displays which ingredients are still needed for each recommended recipe.
5. **Automatic learning:** Repeated unfamiliar words can be classified as units or stop words using the parser's frequency and contextual rules.

These cases illustrate how the system derives its output from its processing and recommendation procedures.

## 10. Failure Analysis

The evaluation identified several limitations in the current implementation.

**Missing vocabulary:** The parser failed to recognize the general term "noodles" because the dictionary contains specific entries such as "rice noodles" and "egg noodles" but not the general term.

**Fuzzy-matching error:** The word "better" was incorrectly matched to "butter" because the two words are sufficiently similar under the edit-distance approach.

**Context-dependent interpretation:** The word "sabaw" was interpreted as "broth" even when it described a dish rather than an ingredient.

**Dish-type overlap:** Some recipes share ingredients despite belonging to different dish types. This makes it difficult to distinguish cooking methods or categories using ingredient similarity alone.

These errors show that the system's performance depends not only on its similarity calculations but also on dictionary coverage and the parser's ability to interpret ingredient expressions.

## 11. Limitations and Societal Considerations

The system currently covers only 100 recipes, which cannot represent the full diversity of Filipino cuisine. Its regional distribution is also uneven, with only six Mindanao recipes compared with 33 from Luzon and 18 from the Visayas. As a result, recommendations may give greater visibility to dishes from more represented regions.

Although the ingredient dictionary contains aliases from several Philippine languages, coverage is uneven. Tagalog and Cebuano/Bisaya have more entries, while some other regional languages have fewer documented ingredient expressions. Users whose vocabulary is underrepresented may experience lower recognition accuracy or receive less relevant recommendations.

The evaluation also has limitations. The parser was tested using synthetic AI-assisted phrases, and the expected ingredient labels were standardized using the same dictionary. The recommender's 50 test queries were simulated from existing recipes and used standardized ingredients, meaning the recommender evaluation does not directly measure how well the parser handles real-world multilingual inputs.

These limitations matter because food is closely connected to regional identity, language, and local cooking practices. A system that does not adequately represent regional ingredients and recipes may unintentionally make some cuisines less visible. Expanding the dataset, improving language coverage, and testing with actual users would help make the system more inclusive and representative.

## 12. Project Team

**Developed by:**

- Jade Lyn M. Roco
- Ivy G. Ringcunada

**Course:** DS 170 – Final Project  
**Institution:** University of the Philippines Mindanao

## 13. Acknowledgment and AI Use

AI tools were used as supporting resources during selected stages of development, including brainstorming, debugging, reviewing implementation issues, and assisting with the preparation of test phrases and documentation. The team reviewed and validated the relevant outputs and remains responsible for the final implementation and evaluation.

The detailed AI-use statement and individual contribution log are submitted separately as required by the course.
