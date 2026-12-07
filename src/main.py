from recommender import Recommender
import torch
import torch.nn.functional as F
from prettytable import PrettyTable

def print_movie(movie, sim_score = ""):
    print(movie["title"] + " " + movie["release_year"] + " " + str(sim_score))

cols = ["metascore", "plot", "writers", "directors", "cast", "genres", "keywords"]
weights = [0, 0.5, 3, 4, 1.5, 2, 2]
recommender = Recommender(cols, weights)

search = "Eyes Wide Shut"
[input_series, sim_scores] = recommender.get_similarity_score(search, "title")
sim_scores = sim_scores / torch.max(sim_scores)
print(sim_scores)
top_sim, top_is = torch.topk(sim_scores, k = 50)
top_sim = top_sim.flatten()
top_is = top_is.flatten()

t = PrettyTable(['Title', 'Release Year', 'Meta Score', 'Sim_Score'])
for i in range(len(top_is)):
    index = top_is[i].item()
    sim_score = top_sim[i].item()
    movie = recommender.df.iloc[index]
    t.add_row([movie["title"], int(movie["release_year"]), float(movie["metascore"]), sim_score])

print(t)