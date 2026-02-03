import argparse  # collect input from the command line
import numpy as np
from scipy.sparse import csr_matrix
import threading
import os


# Timeout handler
def timeout_handler():
    print("\n30-minute time limit reached. Terminating...")
    os._exit(0)  # Force exit entire process

# Set up 30-minute timer (1800 seconds)
timer = threading.Timer(1800, timeout_handler)
timer.daemon = True  # Daemon thread - won't prevent program from exiting
timer.start()

#default setting 

in_file="user_movie_rating.npy"
out_file="result.txt"
hash_num=80 
num_bands=12 # 20 was taking to much time and still no output (was the fisrt setting ) 
jacc_tresh=0.5 #similarity threshold
max_buck_size=1500 #skip buckets larger than max
big_prime=20000003 # a prime >max movie id
rand_seed= 1234 # random seed


def parse_args():
    
        #parse config setting
        # creats new parser 'p'  to read form the command line
    p=argparse.ArgumentParser(description="settings") 
    p.add_argument("--input",type=str, default=in_file)
    p.add_argument("--output",type=str, default=out_file)
    p.add_argument("--seed", type=int, default=rand_seed)
    p.add_argument("--num_hashes", type=int, default=hash_num)
    p.add_argument("--bands", type=int, default=num_bands)
    p.add_argument("--threshold", type=float, default=jacc_tresh)
    p.add_argument("--max_bucket_size", type=int, default=max_buck_size)
    p.add_argument("--big_prime", type=int, default=big_prime)
    return p.parse_args()


args = parse_args()
np.random.seed(args.seed)


#loading data 

data= np.load(args.input)
user_ids=data[:,0]
movie_ids=data[:,1]
rating=data[:,2]


#build csr sparse matrix

#number of user and movies
num_users=int(user_ids.max())
num_movies=int(movie_ids.max())

#convert dataset into binary sparse matrix
rows=user_ids-1
cols=movie_ids-1
values=np.ones(len(rows), dtype=np.int8)  

#build matrix
M=csr_matrix((values,(rows,cols)),shape=(num_users,num_movies))

#generate min hash permutaion
num_hashes=args.num_hashes 
permutations=[]

for _ in range(num_hashes):
    perm= np.random.permutation(num_movies)
    permutations.append(perm)

#convert to numpy array for faster indexinf 
permutations=np.array(permutations,dtype=np.int32)


#compute minHash Signatures

# num_users=M.shape[0]
# num_hashes=args.num_hashes

# #initialize signature matrix with a large number
# signature=np.full((num_hashes,num_users),fill_value=num_movies+1,dtype=np.int32)

# for user in range(num_users):
#     movies_watched=M[user].indices #all movie IDs this user watched

#     for h in range(num_hashes):
#         perm=permutations[h] #h-th random permutation

#         #find the first movie (in that perticular permutation) that the user watched
#         for movie in perm:
#             if movie in movies_watched:
#                 signature[h,user]=movie
#                 break


#  MINHASH SIGNATURE COMPUTATION 

num_users = M.shape[0]
num_hashes = args.num_hashes

# Precompute inverse permutations: ranks[h, movie] = position of movie in perm h
ranks = np.empty_like(permutations)
for h in range(num_hashes):
    ranks[h, permutations[h]] = np.arange(num_movies, dtype=np.int32)

# Initialize signature matrix
signature = np.full((num_hashes, num_users), fill_value=num_movies+1, dtype=np.int32)

# Compute signatures
for user in range(num_users):
    movies_watched = M[user].indices
    if movies_watched.size == 0:
        continue

    min_pos = ranks[:, movies_watched].argmin(axis=1)
    signature[:, user] = movies_watched[min_pos]





#LSH banding
num_bands=args.bands #default 20 bands
rows_per_band=num_hashes // num_bands  # 80/20

candidates=set()

for b in range (num_bands):
    start =b* rows_per_band
    end =(b+1) * rows_per_band

    #slice the band

    band =signature[start:end,:] #shape (rows_per_band,num_uers)

    buckets={}

    for user in range(num_users):
        #convert small signatures into ytes
        key=hash(band[:,user].tobytes())

        if key not in buckets:
            buckets[key]=[user]

        else:

            if buckets[key] is None:
                continue

            if len(buckets[key]) > args.max_bucket_size:
                # Do NOT add candidates or append new users
                buckets[key]=None
                continue

            #add all new candidate pairs
            for other in buckets[key]:
                candidates.add((other,user))
            buckets[key].append(user)

#Jaccard Similarity
threshold = args.threshold

# Clear the output file first
open(args.output, "w").close()

for (u1, u2) in candidates:

    # get movie lists for both users
    movies1 = set(M[u1].indices)
    movies2 = set(M[u2].indices)

    # compute Jaccard
    intersection = len(movies1 & movies2)
    union = len(movies1 | movies2)
    jaccard = intersection / union if union > 0 else 0

    # threshold 
    if jaccard > threshold:
        # Write immediately to file
        with open(args.output, "a") as f:
            f.write(f"{u1+1},{u2+1}\n")