import os
from pandas.api.types import is_numeric_dtype
from dotenv import load_dotenv
import pandas as pd
from sentence_transformers import SentenceTransformer
import torch
from similarity import Similarity

class Recommender():
    def __init__(self, col_names, col_weights):
        load_dotenv()
        self.col_names = col_names
        self.col_weights = col_weights
        self.df = pd.read_csv(os.getenv("DATASET_PATH"))
        self.df = self.df.dropna(subset=self.col_names, how="any", axis=0)
        self.df = self.replace_nums(self.df, self.col_names)

        model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
        self.similarities = [Similarity(n, self.df, model) for n in self.col_names]
             
    def replace_nums(self, df, cols):
        for c in cols:
            if is_numeric_dtype(df[c].dtype):
                df[c] = df[c].astype(str)
    
        return df

    def get_similarity_score(self, search, col_name):
        vectors = []
        search_result = self.df.loc[self.df[col_name] == search]

        if search_result is None or len(search_result) == 0:
            return [None, None]

        series = search_result.iloc[0]
        for i, s in enumerate(self.similarities):
            vectors.append(s.get_similarity_score(series) * self.col_weights[i])

        return [series, torch.sum(torch.stack(vectors), dim=0)]

    def get_score_by_bulk(self, ratings, ranges):
        total = None
        for r in ranges:
            print()
            print("-----------------------------------", r.low, r.high)
            weighted_scores = self.get_score_by_df(ratings.get_vectors_in_range(r.low, r.high, r.max_count)) * r.weight

            if total == None:
                total = weighted_scores
            else:
                total += weighted_scores

        return total / torch.max(total)

    def get_score_by_df(self, ratings_df, normalize=True):
        sim_score_list = []
        for i, n in enumerate(ratings_df['Name']):
            row = ratings_df.iloc[i]

            [input_series, sim_scores] = self.get_similarity_score(n, "title")
            if sim_scores is None:
                continue

            top_sim, top_is = torch.topk(sim_scores, k=5)
            print(n + ':', list(top_sim.flatten()))
            sim_score_list.append(sim_scores)

        total = torch.sum(torch.stack(sim_score_list), dim=0)
        if not normalize:
            return total

        return total / torch.max(total)