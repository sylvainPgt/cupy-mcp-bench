Model: gemini-3.5-flash-lite

| Task | without MCP | with MCP |
|---|---|---|
| rfft_power | 5/5 | 5/5 |
| triangular_solve | 2/5 | 5/5 |
| batched_solve | 5/5 | 5/5 |
| sparse_cg | 0/5 | 5/5 |
| fft_convolution | 5/5 | 5/5 |

Mean tool calls per MCP attempt: 1.9
