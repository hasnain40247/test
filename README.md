# Project Setup and Usage

## Requirements

- Python 3.13.7

## Installation

1. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Install the MPE environment:

   ```bash
   cd mpe
   pip install -e .
   ```

## Running the Code

The entry point is `main.py`. Before running, you need to configure the `Config` object in `main.py` with the appropriate model variants.

### Variant 1: EGNN Actor

Set the following in the `Config` object:

```python
actor_type: str = "egnn"
critic_type: str = "gcn_max"
```

Then run:

```bash
python main.py
```

### Variant 2: EMLP Actor

Set the following in the `Config` object:

```python
actor_type: str = "emlp"
critic_type: str = "gcn_max"
```

Then run:

```bash
python main.py
```


They should ideally save themselves periodically within ```ckpt_plot2```