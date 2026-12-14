"""Check exact reproduction against the original local archive (Linux/Python 3.13.5)."""
from pathlib import Path
import hashlib

EXPECTED = {
    'results/per_query.csv': 'c71816dac719039a8b1b2c98c5370545a1d9e4e9a20d8f06f6e092ffed97af16',
    'results/summary.csv': 'aa28c02a17ffb7ce4ce8c11776e968b75ab960a198101f41e2ffb264ad0912d0',
    'results/contrasts.csv': '5247521cd134c08c40ab0b722d542e267e1160e178b97cdeb348f586113b9f7b',
    'results/policies.json': '0cbdda3e5b8c79e09bcf1a8a2342107451f62a8fd446077b04f2998949ba4dab',
    'tokenizer_sensitivity/per_query.csv': '2fd47bd9be97575824e7196b387ccee4099b2efc89901e49cf598234db519da5',
    'tokenizer_sensitivity/summary.csv': '429a586cfeabab0785e8d82de189c1ee9ab4065522365d55b20d9186141aefb5',
}

if __name__ == '__main__':
    failed = []
    for name, expected in EXPECTED.items():
        p = Path(name)
        actual = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else 'MISSING'
        print(('PASS' if actual == expected else 'FAIL'), name, actual)
        if actual != expected:
            failed.append(name)
    raise SystemExit(bool(failed))
