# livekit-plugins-spatialreal is now livekit-plugins-spatialreal-ai

The SpatialReal plugin for LiveKit Agents is now part of
[LiveKit Agents](https://github.com/livekit/agents) and is published as
**`livekit-plugins-spatialreal-ai`**.

## Existing projects: nothing to change

Upgrading this package installs `livekit-plugins-spatialreal-ai`, and
`from livekit.plugins import spatialreal` keeps working: it forwards to the new plugin. Your
constructor arguments, environment variables and `start()` call stay the same.

```bash
pip install -U livekit-plugins-spatialreal
```

The plugin no longer emits the `playback_started` event. `AvatarPlaybackStartedEvent` and
`AvatarProviderConnectionEvent` can still be imported, so existing code does not break, but
handlers registered for them are not called.

## New projects

```bash
pip install livekit-plugins-spatialreal-ai
```

```python
from livekit.plugins import spatialreal_ai

avatar = spatialreal_ai.AvatarSession()
await avatar.start(session, room=ctx.room)
```

When you get around to it, switching an existing project is the same two steps: depend on
`livekit-plugins-spatialreal-ai` and import `spatialreal_ai`. That also removes the
rename warning in the logs.

Earlier versions (up to 1.8.13) stay on PyPI and in this repository's history.
