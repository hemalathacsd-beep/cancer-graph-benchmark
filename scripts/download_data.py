"""Download the three data files from the UCI Machine Learning Repository into data/ and check their MD5 checksums.
WDBC is loaded from scikit-learn and needs no download.  Usage: python scripts/download_data.py"""
import hashlib, io, os, urllib.request, zipfile

DATA = os.path.join(os.path.dirname(__file__), '..', 'data')
FILES = {  # file name: (UCI dataset id, URL slug, MD5 of the file used in the paper)
    'ThoraricSurgery.arff': (277, 'thoracic+surgery+data', 'a3eb84ef7b21eb1faba991cbac831235'),
    'dataR2.csv': (451, 'breast+cancer+coimbra', '7bf9b3a9fa6f7f6f574efa1e7299ce94'),
    'risk_factors_cervical_cancer.csv': (383, 'cervical+cancer+risk+factors', '47f4cde87fb017ae0944847cb1c36fc4'),
}


def md5(b):
    return hashlib.md5(b).hexdigest()


def main():
    os.makedirs(DATA, exist_ok=True)
    for name, (uid, slug, ref) in FILES.items():
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            url = f'https://archive.ics.uci.edu/static/public/{uid}/{slug}.zip'
            print('downloading', url)
            with urllib.request.urlopen(url, timeout=60) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            member = next((m for m in z.namelist() if os.path.basename(m) == name), None)
            if member is None:
                raise SystemExit(f'{name} not found in {url} (contains {z.namelist()}); download it by hand '
                                 f'from https://archive.ics.uci.edu/dataset/{uid}')
            open(path, 'wb').write(z.read(member))
        got = md5(open(path, 'rb').read())
        print(f'{name}: md5 {got}', 'OK' if got == ref else f'(paper used {ref}; check counts printed by cgbench.data)')
    from sklearn.datasets import load_breast_cancer
    load_breast_cancer()
    print('WDBC: available in scikit-learn')


if __name__ == '__main__':
    main()
