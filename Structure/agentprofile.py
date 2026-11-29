
import json
import random
import numpy as np


#### GENERATE AGENT PROFILE JSON.


mapping_dict = {
    1: 'Strong opposition',
    2: 'Strong opposition',
    3: 'Mild opposition',
    4: 'Mild opposition',
    5: 'Neutral/Mixed',
    6: 'Neutral/Mixed',
    7: 'Mild support',
    8: 'Mild support',
    9: 'Strong support',
    10:'Strong support'
}

def create_agents(n_agents, alpha_mode = 'fixed', fixed_alpha = 0.10, mu_mode = 'random', fixed_mu = 0.5):

    agents = [ f'Agent {i + 1}' for i in range(n_agents)]

    personality_dict = {}
    
    


    for agent in agents:

        random_alpha = float(np.random.uniform(0,1))
        random_mu = float(np.random.uniform(0, 1))

        mapping_key = int(np.random.choice(list(mapping_dict.keys())))

        alpha = fixed_alpha if alpha_mode=='fixed' else random_alpha
        mu = fixed_mu if mu_mode == 'fixed' else random_mu
        
        personality_dict[agent] = {
            'Mu': mu,
            'Ideology':  mapping_key,
            'Positioning': mapping_dict[mapping_key],
            'follow': np.random.choice([a for a in agents if a != agent], 2 ,replace= False).tolist(),
            'Alpha': alpha
        }
    
    return personality_dict

def randomizeFeed(inputPosts):
    
    posts = {}

    for i in agents.keys():

        posts[i] = random.sample(inputPosts, 2 )
    return posts



