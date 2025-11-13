<h2>Installation</h2>
<pre>
  python3.12 -m venv .venv
  source .venv/bin/activate
  poetry init
  python server.py
</pre>

<h2>API Endpoints</h2>

<p>All endpoints accept and return <strong>JSON</strong>. Responses are stable and contain filenames, captions, IDs</p>

<hr/>

<h3>POST <code>/text-to-image</code></h3>

<h4>Payload</h4>
<pre>
{
  "query": "A cat sitting somewhere",
  "k": 2
}
</pre>

<ul>
  <li><strong>query</strong> (string, required): text in any language. The system auto-detects language and translates to English if needed.</li>
  <li><strong>k</strong> (int, optional, default = 2): number of results to return.</li>
</ul>

<h4>Processing Flow</h4>
<p>LID → translate (if needed) → preprocess → SigLIP text embedding → FAISS search (image.index) → Δ-gate → optional CLIP bi-encoder rerank → merge scores.</p>

<h4>Response (example)</h4>
<pre>
  [
    {
        "rank": 1,
        "image": "cat.jpeg"
    },
    {
        "rank": 2,
        "image": "girl.jpeg"
    }
]
</pre>

<hr/>

<h3>POST <code>/image-to-text</code></h3>

<h4>Payload</h4>
<pre>
{
  "image_path": "./data/images/coffee.jpeg",
  "k": 2,
  "preferred_language": "es"
}
</pre>

<ul>
  <li><strong>image_path</strong> (string, required): local filesystem path or valid URL.</li>
  <li><strong>k</strong> (int, optional, default = 2): number of results to return.</li>
  <li><strong>preferred_language</strong> (string, optional): If provided, the system attempts to filter or post-translate captions.</li>
</ul>

<h4>Processing Flow</h4>
<p>load image → preprocess → SigLIP image embedding → FAISS search (text.index) → Δ-gate → optional CLIP bi-encoder rerank → merge scores → optional caption translation to preferred_language.</p>

<h4>Response (example)</h4>
<pre>
[
    {
        "rank": 1,
        "text": "una taza de café en un platillo"
    },
    {
        "rank": 2,
        "text": "Una ama de casa en la cocina"
    },
    {
        "rank": 3,
        "text": "Una estudiante en el jardín"
    }
]

</pre>

<hr/>

<h3>POST <code>/build_indices</code></h3>

<p>This endpoint runs the offline pipeline to rebuild the FAISS indices using the current <code>data/images</code> and <code>data/captions</code>.</p>
Following is an HLD on how index is created.

![plot](./index_flow_diagram.png)

<h1> System HLD </h1>

![plot](./flow_diagram.png)
