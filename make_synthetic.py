"""Синтетический CSV в формате imdb_top_1000.csv — с большим количеством
служебных слов, чтобы проверить, что стоп-слова отфильтровываются."""
import random
import pandas as pd
random.seed(0)

family = ["friendship","adventure","magical","children","family","puppy","school","dream","kingdom","fairy","treasure","brave"]
teen   = ["highschool","love","superhero","rebellion","championship","team","crush","battle","academy","tournament","quest","mystery"]
adult  = ["murder","revenge","brutal","crime","violence","war","drugs","assassin","blood","corruption","gang","killer"]
certs = {"family":["U","G","PG","Approved"],"teen":["UA","PG-13","TV-14"],"adult":["A","R","TV-MA"]}
vocab = {"family":family,"teen":teen,"adult":adult}

# Шаблоны с кучей артиклей/предлогов/союзов/местоимений/глаголов
templates = [
 "In this film a young man must go to the city and he will try to {0} with the {1} of his {2}.",
 "After the war he was the one who had to {0} and then they were able to {1} for the {2}.",
 "This is the story of a {0} that he and she have to face as they go up against the {1} and the {2}.",
]
rows=[]
for band,n in [("family",150),("teen",150),("adult",150)]:
    for _ in range(n):
        w=random.sample(vocab[band],k=3)
        overview=random.choice(templates).format(*w)
        rows.append({"Series_Title":"Movie "+str(len(rows)),
                     "Certificate":random.choice(certs[band]),
                     "Overview":overview,
                     "IMDB_Rating":round(random.uniform(6,9),1)})
df=pd.DataFrame(rows).sample(frac=1,random_state=1).reset_index(drop=True)
df.to_csv("synthetic_movies.csv",index=False)
print("rows:",len(df)); print(df["Overview"].iloc[0])
