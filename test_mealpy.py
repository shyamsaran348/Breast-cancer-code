from mealpy import FloatVar, IntVar
from mealpy.swarm_based.WaOA import OriginalWaOA

def fitness_function(solution):
    return solution[0]**2 + solution[1]**2

problem_dict = {
    "bounds": [
        FloatVar(lb=-5., ub=5.),
        IntVar(lb=-5, ub=5)
    ],
    "minmax": "min",
    "obj_func": fitness_function
}

model = OriginalWaOA(epoch=5, pop_size=10)
g_best = model.solve(problem_dict)
print("SUCCESS", g_best.solution)
