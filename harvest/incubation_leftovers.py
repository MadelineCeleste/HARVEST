import numpy as np
from . import ellipsoids as ells

def incubation(clusters, clusters_y, affine_ranks, n_opt, eel, seed, evaluate, archive, active_cores):

    #### alright so, we draw d - rank people ; from d clusters ; BUT those cluster need to be at least EEL apart. In practise, that's always the case honestly. But better safe than sorry

    active_cores = [core for core in active_cores if core is not None]

    rng = np.random.default_rng(seed)

    members = clusters["clusters"]
    n_dim = members[0].shape[1]

    pending = [cid for cid in range(n_opt, len(members)) if affine_ranks[cid] < n_dim]

    seed_ids = []
    spacing = eel

    while pending and len(seed_ids) < n_dim and spacing >= 1e-12:
        for cid in pending:
            head = members[cid][0]
            if all(np.linalg.norm(head-members[j][0]) > spacing for j in seed_ids):
                seed_ids.append(cid)
                pending.remove(cid)
                break
        else:
            spacing *= 0.5#just spacing extension in case of

    working_x = np.vstack(members + clusters["incubated"])

    #clusters are choosen so now we draw the actual points, with a reflection for out of bound ones. Draw is done in a hyper-sphere around the choosen seed. Also in case of packed optima we redraw if we find we sample in a quadratic core.

    for cid in seed_ids:
        seed = members[cid][0]
        n_draw = n_dim - affine_ranks[cid]

        distances = np.linalg.norm(working_x - seed, axis=1)
        distinct = distances[distances > 0]
        radius = 0.5*(distinct.min() if distinct.size else eel)
        companions = []

        for _ in range(n_draw):
            for attemp in range(1000):
                direction = rng.normal(size=n_dim)
                direction /= np.linalg.norm(direction)
                distance = radius*rng.random()**(1/n_dim)

                point = (seed+distance*direction)%2
                point = np.minimum(point, 2-point)

                if any(ells.check_containement(point, core) for core in active_cores):
                    continue

                companions.append(point)
                break

        companions = np.asarray(companions).reshape(-1,n_dim)

        #HV-test now to check if yes or now we have points that do belond in the same cluster
        #again, HV-tests should probably be normalized. I think. We repeat it like three times..

        seed_y = clusters_y["clusters_y"][cid][0]
        passed = np.empty(len(companions), dtype=bool)
        companions_y = np.empty(len(companions))
        companion_rows = np.empty(len(companions), dtype=np.intp)

        for i, companion in enumerate(companions):
            distance = np.linalg.norm(companion - seed)
            n_hv = 1+int(np.floor(distance/eel))

            x_test = np.linspace(seed, companion, n_hv+2)[1:]
            y_test = evaluate(x_test)
            companion_rows[i] = archive.arxiv_i - 1

            companions_y[i] = y_test[-1]
            floor = min(seed_y, companions_y[i])
            passed[i] = np.all(y_test[:-1] >= floor)

        clusters["incubated"][cid] = np.vstack((clusters["incubated"][cid], companions[passed]))
        clusters_y["incubated"][cid] = np.concatenate((clusters_y["incubated"][cid], companions_y[passed]))
        clusters["incubated_rows"][cid] = np.concatenate((clusters["incubated_rows"][cid], companion_rows[passed]))
        working_x = np.vstack((working_x, companions[passed]))
