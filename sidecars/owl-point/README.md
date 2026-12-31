# owl-point

A standalone CPU service for proposing a point on a screenshot. It sends a PNG and a short prompt to a configured local vision server. It returns coordinates for review and has no mouse, keyboard, browser or desktop driver.

## Run locally

Use Python 3.13 and a running vision backend. The backend must support GET /health with a JSON status of ok and non-streaming POST /v1/chat/completions with an inline PNG. Point responses must be a JSON object with exactly one point_2d field holding a pair of integers from 0 to 1000, or null. The backend is responsible for image inference. The service validates its response.

Run these commands from this directory.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
OWL_BACKEND=http://127.0.0.1:8080 OWL_MODEL=gui-owl-1.5-8b .venv/bin/python -m owl_point.server
```

The service defaults to 127.0.0.1:8081. OWL_POINT_HOST and OWL_POINT_PORT select the listener. OWL_BACKEND is a trusted base URL without /v1. OWL_MODEL selects the model. Screenshots are sent to that backend. There is no authentication in this service. Keep the listener private, and consider the backend's caching and retention policy.

## Use a container

Attach the backend to the same private Docker network with the alias vision. The example publishes the point service on loopback only.

```sh
docker build -f Containerfile -t owl-point .
docker run --rm --network vision-net -p 127.0.0.1:8081:8081 \
  -e OWL_BACKEND=http://vision:8080 owl-point
```

## Request a proposal

```python
import base64, json, pathlib, urllib.request
png = base64.b64encode(pathlib.Path("screen.png").read_bytes()).decode()
body = {"png": png, "target": "Save button", "verify": True}
request = urllib.request.Request(
    "http://127.0.0.1:8081/v1/point",
    json.dumps(body).encode(),
    {"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=100) as response:
    print(json.load(response))
```

Supply one target selector with the base64 PNG.

| Fields | Meaning |
| --- | --- |
| target | A named element on the current screen |
| control, row | Locate a control and an independent row label, combining the control column and label row |
| steps, confirmed | Select the next item after an exact confirmed prefix of an explicit ordered list |

The response includes point_2d, pixel coordinates xy, image dimensions, elapsed ms, cache_n when supplied by the backend, and requires_review=true. With verify=true an additional visibility question can reject a proposed point. A null result means no proposal. A valid coordinate or positive visibility answer is no guarantee of presence.

For checkboxes a unique nearby square can refine the point. In a repeated two-column form, a target ending in “value” that lands in the gap requires a second label lookup. The service can return raw_point_2d and refinement for inspection. These are geometric heuristics. Review them on your own layouts, especially dark themes and dense tables.

GET /health checks the backend. The service accepts a single active request, a maximum 24 MiB JSON body, and a single non-animated PNG up to 16 megapixels. Busy requests receive 429. Invalid inputs receive 400, invalid backend responses 502.

## Tests

```sh
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q tests
```

Fixtures are synthetic. Tests require no running model. This optional example is isolated from the Rust workspace and distributed under the accompanying MIT license.
