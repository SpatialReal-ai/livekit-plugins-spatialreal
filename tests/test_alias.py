import logging


def test_old_import_path_forwards_and_logs_a_rename_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.spatialreal"):
        from livekit.plugins import spatialreal, spatialreal_ai

    assert spatialreal.AvatarSession is spatialreal_ai.AvatarSession
    assert spatialreal.SpatialRealException is spatialreal_ai.SpatialRealException
    assert spatialreal.AvatarPlaybackStartedEvent
    assert spatialreal.AvatarProviderConnectionEvent
    assert any("renamed to livekit-plugins-spatialreal-ai" in r.getMessage() for r in caplog.records)
