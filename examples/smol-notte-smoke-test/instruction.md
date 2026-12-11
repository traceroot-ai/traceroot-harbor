Use the `notte` MCP browser tools (do NOT use curl, wget, python requests, or built-in WebFetch) to do the following:

1. Start a Notte browser session with `manage_browsers` and note its `browser_id`.
2. Navigate to `https://example.com` using Notte.
3. Observe or scrape the page to read its main `h1` heading text and page title.
4. Stop the Notte browser session cleanly with `manage_browsers` (`action="stop"`).
5. Create `/workspace/answer.json` with valid JSON matching:
   ```json
   {
     "browser_id": "<the notte browser_id you started>",
     "heading": "<exact h1 heading text>",
     "stopped": true
   }
   ```
