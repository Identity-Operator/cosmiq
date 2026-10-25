# Security

## Reporting a vulnerability

Please don't open a public issue. Report it privately through GitHub's
**Security → Report a vulnerability** on this repository. We'll acknowledge it, fix it, and
credit you if you'd like.

## Rules the code follows

- **No pickle** across any process or network boundary. Programs, jobs and results travel
  as versioned JSON and plain arrays.
- **TLS certificate checks are always on**, including for custom hosts.
- **Unit tests never use the network**, so a test can't leak a token or depend on a server.
- **Tokens never appear in URLs, logs or error messages.**
