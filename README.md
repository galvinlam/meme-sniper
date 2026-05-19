# Meme Sniper

<p>
  <a href="https://github.com/galvinlam/meme-sniper" target="_blank" rel="noopener">
    GitHub Repository
  </a>
</p>

A Solana meme-coin screening and signal engine. It watches fast-moving launch venues, turns raw on-chain events into token candidates, scores them through configurable rules, and publishes trade signals only when the setup passes liquidity, momentum, buyer-quality, and safety gates.

The project started as a way to understand what happens in the first few minutes of a token launch. The hard part is not just detecting new coins. It is deciding which launches are actually tradeable before the opportunity disappears, while keeping enough runtime state to explain why a token was skipped or promoted.

![Meme Sniper dashboard](docs/assets/meme-sniper.jpg)

## What It Demonstrates

- Streaming Solana watchers for PumpPortal, PumpSwap, and Raydium-style launch events.
- Candidate, watchlist, and hotlist state machines backed by Valkey.
- Configurable screening rules for liquidity, buyer breadth, momentum, maturity, and tradeability.
- Signal-quality tracking so fired signals can be reviewed after the fact.
- Feature gates that separate observation, signal emission, and trading execution.
- Operator scripts for audits, market pulse checks, engine status, and signal-quality review.
- Unit and integration tests around scoring, stores, watchers, workers, state transitions, and health checks.

## Architecture

![Meme Sniper architecture](docs/assets/architecture.svg)

## Run Locally

Install dependencies with Poetry:

```powershell
python -m pip install poetry
poetry install
```

Start Valkey or Redis locally, copy `.env.example` to `.env`, then run:

```powershell
poetry run meme-sniper
```

Run tests:

```powershell
poetry run pytest -q
```

## Repository Scope

This public copy includes the engine code, tests, config examples, selected operator scripts, container files, screenshot, and architecture diagram. It excludes runtime logs, temp audits, private RPC endpoints, credentials, VPS service state, and trading wallet material.

Trading requires separate infrastructure and explicit runtime configuration. The safe default is observation and signal review.
