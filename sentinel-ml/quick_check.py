import json, tempfile, uuid, urllib.request
from pathlib import Path
import cv2, numpy as np

def run():
    # Create sample image and test endpoints
    p = Path(tempfile.gettempdir()) / 'sentinel_test.jpg'
    cv2.imwrite(str(p), np.zeros((640, 640, 3), dtype=np.uint8))
    print('Health:', json.loads(urllib.request.urlopen('http://127.0.0.1:8000/api/health').read().decode()))
    b = '----Sentinel' + uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="sentinel_test.jpg"\r\nContent-Type: image/jpeg\r\n\r\n').encode() + p.read_bytes() + f'\r\n--{b}--\r\n'.encode()
    req = urllib.request.Request('http://127.0.0.1:8000/api/detect?conf_threshold=0.5', data=body, headers={'Content-Type': f'multipart/form-data; boundary={b}'}, method='POST')
    print('Detect:', json.loads(urllib.request.urlopen(req).read().decode()))

if __name__ == '__main__':
    run()
