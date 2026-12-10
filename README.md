# MOVIE RECOMMENDER 

Movie recommender based on applying cosine similarity to embeddings of the dataset and user input. Allows similarity to be calculated per movie descriptor. For example, the recommender can be configured to give more weight to genre when calculating the similarity matrix for a given input

### Overview
- Dataset: https://www.kaggle.com/datasets/raedaddala/100000-movies-100-years-of-data-rich-metadata
- Embedding model: Qwen/Qwen3-Embedding-0.6B
- For example usage: `python3 src/main.py`

### How The Example Works
1. Parse through movie dataset (set `DATASET_PATH` env variable) and create a similarity matrix for each column (ex. title, plot, directors, etc...)
2. Parse through the `ratings.csv` exported from user's letterboxd profile (set `RATING_PATH` env variable)
3. For each defined rating range (ex. sample 20 from user's movies with ratings between 4.5 and 5), get similarity scores and combine
4. Sort by similarity, apply filters (ex. exclude movies before 1975), and print top 50

You can configure weights for the dataset columns and rating ranges. For example:
* Directors and keywords should have more influence on similarity score calculation than plot
* Similarity scores from movies that the user rated >= 4.5 should have the highest weight, while low rated movies should have a negative weight

### TODO
- [X] minimum implementation
- [ ] some sort of UI
- [X] movie data weights (ex. genre contributes more to similarity than cast)
- [ ] filters (ex. only return similar movies that were released after 2010)
- [X] update dataset
- [X] recommend movie based on imported letterboxd data
- [ ] clean up + containerize the project
