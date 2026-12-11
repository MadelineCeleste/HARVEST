"""CEC2013 niching benchmarks F1-F20 and their peak scorer

Adapted from Michael G. Epitropakis' official CEC2013 Python benchmark
"""

import math
from pathlib import Path

import numpy as np

# F1: Five-Uneven-Peak Trap
# Variable ranges: x in [0, 30
# No. of global peaks: 2
# No. of local peaks:  3.
def five_uneven_peak_trap(x):

    result = None
    if x >= 0 and x < 2.5:
        result = 80 * (2.5 - x)
    elif x >= 2.5 and x < 5:
        result = 64 * (x - 2.5)
    elif x >= 5.0 and x < 7.5:
        result = 64 * (7.5 - x)
    elif x >= 7.5 and x < 12.5:
        result = 28 * (x - 7.5)
    elif x >= 12.5 and x < 17.5:
        result = 28 * (17.5 - x)
    elif x >= 17.5 and x < 22.5:
        result = 32 * (x - 17.5)
    elif x >= 22.5 and x < 27.5:
        result = 32 * (27.5 - x)
    elif x >= 27.5 and x <= 30:
        result = 80 * (x - 27.5)
    return result

# F2: Equal Maxima
# Variable ranges: x in [0, 1]
# No. of global peaks: 5
# No. of local peaks:  0.
def equal_maxima(x):

    return np.sin(5.0 * np.pi * x) ** 6

# F3: Uneven Decreasing Maxima
# Variable ranges: x in [0, 1]
# No. of global peaks: 1
# No. of local peaks:  4.
def uneven_decreasing_maxima(x):

    return np.exp(-2.0 * np.log(2) * ((x - 0.08) / 0.854) ** 2) * np.sin(5 * np.pi * (x ** 0.75 - 0.05)) ** 6

# F4: Himmelblau
# Variable ranges: x, y in [-6, 6
# No. of global peaks: 4
# No. of local peaks:  0.
def himmelblau(x):

    result = 200 - (x[0] ** 2 + x[1] - 11) ** 2 - (x[0] + x[1] ** 2 - 7) ** 2
    return result

# F5: Six-Hump Camel Back
# Variable ranges: x in [-1.9, 1.9]; y in [-1.1, 1.1]
# No. of global peaks: 2
# No. of local peaks:  2.
def six_hump_camel_back(x):

    x2 = x[0] ** 2
    x4 = x[0] ** 4
    y2 = x[1] ** 2
    expr1 = (4.0 - 2.1 * x2 + x4 / 3.0) * x2
    expr2 = x[0] * x[1]
    expr3 = (4.0 * y2 - 4.0) * y2
    return -1.0 * (expr1 + expr2 + expr3)

# F6: Shubert
# Variable ranges: x_i in  [-10, 10]^n, i=1,2,...,n
# No. of global peaks: n*3^n
# No. of local peaks: many
def shubert(x):

    i = 0
    result = 1
    soma = [0] * len(x)
    D = len(x)

    while i < D:
        for j in range(1, 6):
            soma[i] = soma[i] + j * math.cos((j + 1) * x[i] + j)
        result = result * soma[i]
        i = i + 1

    return -result

# F7: Vincent
# Variable range: x_i in [0.25, 10]^n, i=1,2,...,n
# No. of global optima: 6^n
# No. of local optima:  0.
def vincent(x):

    result = 0
    D = len(x)

    for i in range(0, D):
        result += math.sin(10 * math.log(x[i])) / D
    return result

def modified_rastrigin_all(x):

    result = 0
    D = len(x)
    k = [3, 4]  # The official F10 instance is two-dimensional.

    for i in range(0, D):
        result += 10 + 9 * math.cos(2 * math.pi * k[i] * x[i])
    return -result


# Elementary functions used by the composition benchmarks.

# Sphere function
def FSphere(x):
    return (x ** 2).sum()

# Rastrigin's function
def FRastrigin(x):
    return np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x) + 10)

# Griewank's function
def FGrienwank(x):
    i = np.sqrt(np.arange(x.shape[0]) + 1.0)
    return np.sum(x ** 2) / 4000.0 - np.prod(np.cos(x / i)) + 1.0

# Fixed Weierstrass coefficients; preserve NumPy's original reduction order.
_WEIER_C1 = 0.5 ** np.arange(21)
_WEIER_C2 = 2.0 * np.pi * 3.0 ** np.arange(21)
_WEIER_OFFSET = np.sum(_WEIER_C1 * np.cos(_WEIER_C2 * 0.5))

def FWeierstrass(x):
    terms = np.sum(_WEIER_C1 * np.cos(_WEIER_C2 * (x[:, None] + 0.5)), axis=1)
    return np.add.accumulate(terms)[-1] - len(x) * _WEIER_OFFSET


# FEF8F2 function
def FEF8F2(x):
    shifted = x + 1
    f = 0
    for i in range(len(shifted)):
        left, right = shifted[i], shifted[(i + 1) % len(shifted)]
        f2 = 100.0 * (left ** 2 - right) ** 2 + (1.0 - left) ** 2
        f += 1.0 + f2 ** 2 / 4000.0 - np.cos(f2)
    return f


class CEC2013Function:

    _functions_ = {
        1: five_uneven_peak_trap,
        2: equal_maxima,
        3: uneven_decreasing_maxima,
        4: himmelblau,
        5: six_hump_camel_back,
        6: shubert,
        7: vincent,
        8: shubert,
        9: vincent,
        10: modified_rastrigin_all,
        11: 'CF1',
        12: 'CF2',
        13: 'CF3',
        14: 'CF3',
        15: 'CF4',
        16: 'CF3',
        17: 'CF4',
        18: 'CF3',
        19: 'CF4',
        20: 'CF4',
    }

    _opt_value_ = [
        200.0, 1.0, 1.0, 200.0, 1.031628453489877,
        186.7309088310239, 1.0, 2709.09350557282, 1.0, -2.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
    ]

    _radius_ = [
        0.01, 0.01, 0.01, 0.01, 0.5,
        0.5, 0.2, 0.5, 0.2, 0.01,
        0.01, 0.01, 0.01, 0.01, 0.01,
        0.01, 0.01, 0.01, 0.01, 0.01,
    ]

    _n_opt_ = [2, 5, 1, 4, 2, 18, 36, 81, 216, 12, 6, 8, 6, 6, 8, 6, 8, 6, 8, 8]

    _fe_budget_ = [
        50000, 50000, 50000, 50000, 50000,
        200000, 200000, 400000, 400000, 200000,
        200000, 200000, 200000, 400000, 400000,
        400000, 400000, 400000, 400000, 400000,
    ]

    _n_dim_ = [1, 1, 1, 2, 2, 2, 2, 3, 3, 2, 2, 2, 2, 3, 3, 5, 5, 10, 10, 20]

    def __init__(self, n):

        if not 1 <= n <= 20:
            raise ValueError("CEC2013 function number must be in 1..20")
        self.n = n
        self.f = self._functions_[self.n]

        if n > 10:
            self.init_CF()

    def get_bounds(self):

        if self.n == 1:
            return np.array([0, 30])
        if self.n == 2 or self.n == 3:
            return np.array([0, 1])
        elif self.n == 4:
            return np.array([[-6, 6] for _ in range(self.get_n_dim())])
        elif self.n == 5:
            return np.array([[-1.9, 1.9], [-1.1, 1.1]])
        elif self.n == 6 or self.n == 8:
            return np.array([[-10, 10] for _ in range(self.get_n_dim())])
        elif self.n == 7 or self.n == 9:
            return np.array([[0.25, 10] for _ in range(self.get_n_dim())])
        elif self.n == 10:
            return np.array([[0, 1] for _ in range(self.get_n_dim())])
        elif self.n > 10:
            return np.array([[-5, 5] for _ in range(self.get_n_dim())])

    def get_opt_value(self):
        return self._opt_value_[self.n - 1]

    def get_radius(self):
        return self._radius_[self.n - 1]

    def get_n_opt(self):
        return self._n_opt_[self.n - 1]

    def get_fe_budget(self):
        return self._fe_budget_[self.n - 1]

    def get_n_dim(self):
        return self._n_dim_[self.n - 1]

    def init_CF(self):

        self.cf_C = 2000
        self.f_bias = 0

        def __load_rotmat(fname):

            M = []

            with open(fname, 'r') as f:

                tmp = np.zeros((self.get_n_dim(), self.get_n_dim()))
                cline = 0
                ctmp = 0
                for line in f:
                    line = line.split()
                    if line:
                        line = [float(i) for i in line]
                        # re initialize array when reached dim
                        if ctmp % self.get_n_dim() == 0:
                            tmp = np.zeros((self.get_n_dim(), self.get_n_dim()))
                            ctmp = 0

                        # add line to tmp
                        tmp[ctmp] = line[:self.get_n_dim()]
                        # if we loaded self.__nofunc_ * self.__dim_-1 lines break
                        if cline >= self.get_n_opt() * self.get_n_dim() - 1:
                            break
                        # add array to M_ when it is fully created
                        if cline % self.get_n_dim() == 0:
                            M.append(tmp)
                        ctmp = ctmp + 1
                        cline = cline + 1

            return M

        path = Path(__file__).resolve().parent

        o = np.loadtxt(path / 'cec2013_datafiles' / 'optima.dat')
        if o.shape[1] >= self.get_n_dim():
            self.cf_o = o[:self.get_n_opt(), :self.get_n_dim()]

        if self.f == 'CF1' or self.f == 'CF2':
            self.cf_M = [np.eye(self.get_n_dim())] * self.get_n_opt()
        elif self.f == 'CF3' or self.f == 'CF4':
            self.cf_M = __load_rotmat(path / 'cec2013_datafiles' / f'{self.f}_M_D{self.get_n_dim()}.dat')

        if self.f == 'CF1':
            self.cf_sigma = np.ones(self.get_n_opt())
            self.cf_lambda = np.array([1.0, 1.0, 8.0, 8.0, 1.0 / 5.0, 1.0 / 5.0])
            self.cf_funcs = {
                0: FGrienwank,
                1: FGrienwank,
                2: FWeierstrass,
                3: FWeierstrass,
                4: FSphere,
                5: FSphere,
            }
            self.bias = np.zeros(self.get_n_opt())
        if self.f == 'CF2':
            self.cf_sigma = np.ones(self.get_n_opt())
            self.cf_lambda = np.array([1.0, 1.0, 10.0, 10.0, 1.0 / 10.0, 1.0 / 10.0, 1.0 / 7.0, 1.0 / 7.0])
            self.cf_funcs = {
                0: FRastrigin,
                1: FRastrigin,
                2: FWeierstrass,
                3: FWeierstrass,
                4: FGrienwank,
                5: FGrienwank,
                6: FSphere,
                7: FSphere,
            }
            self.bias = np.zeros(self.get_n_opt())
        if self.f == 'CF3':
            self.cf_sigma = np.array([1.0, 1.0, 2.0, 2.0, 2.0, 2.0])
            self.cf_lambda = np.array([1.0 / 4.0, 1.0 / 10.0, 2.0, 1.0, 2.0, 5.0])
            self.cf_funcs = {
                0: FEF8F2,
                1: FEF8F2,
                2: FWeierstrass,
                3: FWeierstrass,
                4: FGrienwank,
                5: FGrienwank,
            }
            self.bias = np.zeros(self.get_n_opt())
        if self.f == 'CF4':
            self.cf_sigma = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
            self.cf_lambda = np.array([4.0, 1.0, 4.0, 1.0, 1.0 / 10.0, 1.0 / 5.0, 1.0 / 10.0, 1.0 / 40.0])
            self.cf_funcs = {
                0: FRastrigin,
                1: FRastrigin,
                2: FEF8F2,
                3: FEF8F2,
                4: FWeierstrass,
                5: FWeierstrass,
                6: FGrienwank,
                7: FGrienwank,
            }
            self.bias = np.zeros(self.get_n_opt())

        self.fmaxi = np.zeros(self.get_n_opt())
        x5 = 5 * np.ones(self.get_n_dim())

        for i in range(self.get_n_opt()):
            tmpx = np.divide(x5, self.cf_lambda[i])  # z_i = (x)/\lambda_i
            z = np.dot(tmpx, self.cf_M[i])  # Multiply z_i * M_i
            self.fmaxi[i] = self.cf_funcs[i](z)

        self.f = self._cf_evaluate

    def _cf_compute_weights(self, x):
        # Python's original sum is left-to-right, unlike np.sum's pairwise
        # reduction: accumulate retains its arithmetic while batching basins.
        squared = (x - self.cf_o) ** 2
        summed = np.add.accumulate(squared, axis=1)[:, -1]
        weights = np.exp(-summed / (2 * self.get_n_dim() * self.cf_sigma * self.cf_sigma))
        maxw = np.max(weights)
        weights[weights != maxw] *= 1 - maxw ** 10
        total = np.sum(weights)
        if total == 0:
            weights[:] = 1 / self.get_n_opt()
        else:
            weights /= total
        return weights

    def _cf_evaluate(self, x):

        fi = np.zeros(self.get_n_opt())
        weights = self._cf_compute_weights(x)

        for i in range(self.get_n_opt()):
            tmpx = np.divide(x - self.cf_o[i], self.cf_lambda[i])  # Calculate z_i = (x - o_i)/\lambda_i
            z = np.dot(tmpx, self.cf_M[i])
            fi[i] = self.cf_funcs[i](z)

        tmpsum = np.zeros(self.get_n_opt())
        for i in range(self.get_n_opt()):
            tmpsum[i] = weights[i] * (self.cf_C * fi[i] / self.fmaxi[i] + self.bias[i])

        return -np.sum(tmpsum) + self.f_bias

    def find_optima(self, x, y, accuracy):

        sorted_index = np.argsort(y)[::-1]
        x = x[sorted_index, :]
        y = y[sorted_index]

        seeds_idx = self.find_seed_indices(x)

        count = 0
        goidx = []

        for idx in seeds_idx:

            seed_fitness = y[idx]

            if math.fabs(seed_fitness - self.get_opt_value()) <= accuracy:
                count = count + 1
                goidx.append(idx)

            if count == self.get_n_opt():
                break

        seeds = x[goidx]

        return (count, seeds)

    def find_seed_indices(self, x):

        seeds = []
        seeds_idx = []

        for i, x_val in enumerate(x):
            found = False
            for j, sx in enumerate(seeds):
                dist = math.sqrt(sum((x_val - sx) ** 2))

                if dist <= self.get_radius():
                    found = True
                    break

            if not found:
                seeds.append(x_val)
                seeds_idx.append(i)

        return seeds_idx
