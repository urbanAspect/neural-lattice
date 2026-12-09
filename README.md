# Neural Lattice

**A dense neural network you can turn in your hands.**

### ▶ [Open the live demo](https://urbanAspect.github.io/neural-lattice/)

[![Neural Lattice: a dense neural network rendered in 3D, every layer a glass plane of neurons, every weight a line of light](docs/preview.png)](https://urbanAspect.github.io/neural-lattice/)

Each layer is a tilted glass plane of neurons. Every neuron is wired to every neuron of the
next layer, so every line you see is one weight (one multiply in the hardware).
Add or remove hidden layers and watch new connections grow in and old ones melt away while the
camera reframes itself. Drag to turn the network and see how dense the wiring really is.

It started as a visual aid while learning how neural networks map onto FPGAs: textbook
diagrams show a few tidy arrows, while the real thing is a solid block of connections.

## Controls

| Action | How |
|---|---|
| Turn the network | drag |
| Add a hidden layer | `+` button, `+` or `↑` |
| Remove a hidden layer | `−` button, `-` or `↓` |

The caption at the bottom counts layers, neurons and connections as you change the shape.

## Run it locally

No build step and no dependencies to install. It's plain HTML and ES modules, with
[three.js](https://threejs.org/) r160 vendored in `vendor/`.
ES modules need a web server, so opening the file directly won't work:

```bash
git clone https://github.com/urbanAspect/neural-lattice.git
cd neural-lattice
python3 -m http.server 8000
# open http://localhost:8000
```

## How it's built

- **three.js** scene: neurons are a point cloud with a custom glow shader, weights are one `LineSegments` buffer, and the layout lives in `main.js`.
- **Bloom post-processing** (`UnrealBloomPass`) makes the front of the network glow while the back recedes.
- **Renders only when something changes.** While the scene is still it accumulates jittered
  samples into one clean anti-aliased frame, so an idle tab costs almost nothing.
- Layer changes are animated wire by wire, in random order, so the network never flickers.

## License

MIT, see [LICENSE](LICENSE). three.js is MIT-licensed by the three.js authors.
