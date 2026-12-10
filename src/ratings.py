from dotenv import load_dotenv
import pandas as pd
import os

class Ratings():
    def __init__(self):
        load_dotenv()
        self.df = pd.read_csv(os.getenv("RATINGS_PATH"))

    def get_vectors_in_range(self, l_bound, r_bound, sample=None):
        in_ratings = self.df.loc[(self.df['Rating'] >= l_bound) & (self.df['Rating'] <= r_bound)]
        if sample is not None:
            in_ratings = in_ratings.sample(n=sample)

        return in_ratings

    def exists(self, name):
        found = self.df.loc[self.df['Name'] == name]
        if found is None or len(found) == 0:
            return False

        return True


        

        
