import sympy
from pathlib import Path


PRIME_POWER_FILE = "prime_powers.txt"

def get_prime_powers():
    if Path(PRIME_POWER_FILE).exists():
        with open(PRIME_POWER_FILE, "r") as f:
            prime_powers = [int(line.strip()) for line in f]
    else:
        prime_powers = []
        LIMIT = 1_000_000

        for p in range(2, LIMIT):
            if sympy.isprime(p):
                power = p 
                while power < LIMIT:
                    prime_powers.append(power)
                    power *= p

        prime_powers = list(set(prime_powers))
        prime_powers.sort()
        with open(PRIME_POWER_FILE, "w") as f:
            for pp in prime_powers:
                f.write(f"{pp}\n")
    return prime_powers