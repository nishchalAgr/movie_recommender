from recommender import Recommender
from ratings import Ratings
import torch
import torch.nn.functional as F
from prettytable import PrettyTable
from ratingrange import RatingRange

def print_movie(movie, sim_score = ""):
    print(movie["title"] + " " + movie["release_year"] + " " + str(sim_score))

cols = ["metascore", "plot", "writers", "directors", "cast", "genres", "keywords"]
weights = [0, 0.5, 3, 3, 1.5, 2, 2]
recommender = Recommender(cols, weights)
ratings = Ratings()
ranges = [
    RatingRange(weight=-0.5, high=2.5, max_count=10),
    RatingRange(weight=0.5, low=4, high=4, max_count=20),
    RatingRange(weight=1, low=4.5, max_count=10)
]
sim_scores = recommender.get_score_by_bulk(ratings, ranges)

print(sim_scores)
top_sim, top_is = torch.topk(sim_scores, k = 10000)
top_sim = top_sim.flatten()
top_is = top_is.flatten()

t = PrettyTable(['Title', 'Release Year', 'Meta Score', 'Sim_Score'])
count = 0
for i in range(len(top_is)):
    if count >= 50:
        break

    index = top_is[i].item()
    sim_score = top_sim[i].item()
    movie = recommender.df.iloc[index]
    title, year, metascore = movie["title"], int(movie["release_year"]), float(movie["metascore"])
    if ratings.exists(title) or year < 1975 or metascore < 60:
        continue
    t.add_row([title, year, metascore, sim_score])
    count += 1

print(t)