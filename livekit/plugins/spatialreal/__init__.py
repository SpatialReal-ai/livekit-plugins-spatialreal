# Copyright 2026 SpatialReal.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compatibility alias for ``livekit.plugins.spatialreal_ai``.

This package was renamed to ``livekit-plugins-spatialreal-ai``. Installing it installs the new
package, and this module forwards to ``livekit.plugins.spatialreal_ai``, so existing code keeps
working unchanged.
"""

import logging
from dataclasses import dataclass
from typing import Literal

from livekit.plugins.spatialreal_ai import AvatarSession, SpatialRealException

from .version import __version__

__all__ = [
    "AvatarSession",
    "AvatarPlaybackStartedEvent",
    "AvatarProviderConnectionEvent",
    "SpatialRealException",
    "__version__",
]


# Kept so existing imports keep working. The plugin no longer emits these events.
@dataclass(frozen=True)
class AvatarPlaybackStartedEvent:
    request_id: str
    source: str
    observed_at: float


@dataclass(frozen=True)
class AvatarProviderConnectionEvent:
    state: Literal["connected", "recovering", "recovered", "failed"]
    reason: str
    attempt: int
    generation: int
    observed_at: float


logging.getLogger("livekit.plugins.spatialreal").warning(
    "livekit-plugins-spatialreal has been renamed to livekit-plugins-spatialreal-ai. Your code "
    "keeps working; to drop this notice, depend on livekit-plugins-spatialreal-ai and import "
    "`from livekit.plugins import spatialreal_ai`."
)
