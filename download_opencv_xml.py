import urllib.request
from pathlib import Path

url = 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'
dest = Path('C:/Users/iSpan/Documents/Opencv/cvtest/.venv/Lib/site-packages/cv2/data/haarcascade_frontalface_default.xml')
dest.parent.mkdir(parents=True, exist_ok=True)
urllib.request.urlretrieve(url, dest)
print(f'downloaded to {dest}')
