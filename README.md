# FractalNet in production

**Full article (German): [bogatyrev.de/fractal_net_production.html](https://bogatyrev.de/fractal_net_production.html)**

Serves the INT8 model with FastAPI and ONNX Runtime on an ordinary server without a graphics card. Image
preparation and inference run in a thread pool, so the event loop stays free.

Copy `onnx_models/fractal_net_int8.onnx` from
[onnx-int8-quantization](https://github.com/bogatyrev74/onnx-int8-quantization) here first.

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000 --workers 1
curl -F "file=@image.jpg;type=image/jpeg" http://127.0.0.1:8000/predict
```

Or with Docker: `docker compose up --build -d`. API documentation: `http://localhost:8000/docs`.

The folder `deploy/` contains the systemd service (Unix socket), nginx with HTTPS, a deployment script and an
example for GitHub Actions. Replace `ihre-domain.de` and keep the SSH key in the repository secrets. One
worker is enough, because ONNX Runtime spreads the work over the cores itself.

The API has no login. Server and prediction were tested, the Docker image and the files in `deploy/` were not.

## License

[MIT](LICENSE) · Alexander Bogatyrev · [bogatyrev.de](https://bogatyrev.de)
