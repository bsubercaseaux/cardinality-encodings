from __future__ import annotations

import math
import itertools
from typing import Dict, Iterable, List, Sequence, Tuple, Optional

from pysat.formula import CNF, IDPool
from pysat.card import CardEnc, EncType
from pysat.solvers import Solver

from gpe import amk_gpe
from dpe import amk_dgpe


def test_contradiction(n, k, enc):
    cnf = CNF()
    vpool = IDPool()
    x = lambda i: vpool.id(f"x{i}")
    cnf.append([x(i) for i in range(1,n+1)])
    cnf.append([-x(i) for i in range(1,n+1)])


    cnf_res, vpool = enc([x(i) for i in range(1,n+1)], k, vpool=vpool)
    cnf.extend(cnf_res.clauses)

    al_clauses = CardEnc.atleast(lits=[x(i) for i in range(1,n+1)], bound=k+1, vpool=vpool, encoding=EncType.seqcounter).clauses
    cnf.extend(al_clauses)

    with Solver(name="cadical195", bootstrap_with=cnf) as solver:
        sol = solver.solve()
       
        print(sol)
        if sol:
            print(f"Error for n={n}, k={k}, enc={enc.__name__}")
            model = solver.get_model()
            print(model)

            for v, t in vpool.id2obj.items():
                # if model[v] > 0:
                print(f"{t} = {v} -> {model[v-1] > 0}")

            exit(1)


        # assert sol == False
def test_satisfiable(n, k, enc):
    cnf = CNF()
    vpool = IDPool()
    x = lambda i: vpool.id(f"x{i}")
    cnf.append([x(i) for i in range(1,n+1)])
    cnf.append([-x(i) for i in range(1,n+1)])


    for m in [1,2,3]:
        cnf_res, vpool = enc([x(i) for i in range(1,3*m+1)], k, vpool=vpool)
        cnf.extend(cnf_res.clauses)

    with Solver(name="cadical195", bootstrap_with=cnf) as solver:
        sol = solver.solve()
       
        print(sol)
        if not sol:
            print(f"Error for n={n}, k={k}, enc={enc.__name__}")
            model = solver.get_model()
            print(model)

            for v, t in vpool.id2obj.items():
                # if model[v] > 0:
                print(f"{t} = {v} -> {model[v-1] > 0}")

            exit(1)


        # assert sol == False

def sat_pigeon_test(pigeons, holes, k, encoder_func):
    cnf = CNF()
    vpool = IDPool()
    x = lambda i, j : vpool.id(f"x_{i}_{j}")

    for i in range(1, pigeons+1):
        cnf.append([x(i, j) for j in range(1, holes+1)])
    
    for j in range(1, holes+1):
        card, vpool = encoder_func(lits=[x(i, j) for i in range(1, pigeons+1)], bound=k, vpool=vpool)
        cnf.extend(card.clauses)

    cnf.to_file("test_sat.cnf")
    with Solver(name="cadical195", bootstrap_with=cnf) as solver:
        sol = solver.solve()
       
        print(sol)
        if not sol:
            print(f"Error for pigeons={pigeons}, holes={holes}, k={k}, enc={encoder_func.__name__}")
            model = solver.get_model()
            print(model)

            # for v, t in vpool.id2obj.items():
            #     # if model[v] > 0:
            #     print(f"{t} = {v} -> {model[v-1] > 0}")

            exit(1)


        # assert sol == False

def main():
    ns = list(range(4, 21, 1))

    sat_pigeon_test(10, 5, 2, amk_gpe)
    # ks = [2,3,4]
    # ks = [2,3]
    # for k in ks:
    #     for n in ns:
    #         print(f"n = {n}")
    #         # test_contradiction(n, k, amk_gpe)
    #         sat_pigeon_test(n*k, n, k, amk_gpe)
    #         # test_satisfiable(n, k, amk_gpe)
    #         # test_satisfiable(n, k, amk_dgpe)
    #         # test_contradiction(n, k, amk_dgpe)

if __name__ == "__main__":
    main()