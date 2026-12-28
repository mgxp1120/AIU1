from tools.download_polyhaven_textures import choose_diffuse_file


def test_prefers_small_diffuse_and_rejects_technical_maps():
    tree = {
        "2k": {
            "Diffuse": {"jpg": {"url": "https://example.test/wood_2k_diffuse.jpg", "size": 9000}},
            "nor_gl": {"png": {"url": "https://example.test/wood_2k_nor_gl.png", "size": 8000}},
        },
        "1k": {
            "Diffuse": {"jpg": {"url": "https://example.test/wood_1k_diffuse.jpg", "size": 3000}},
            "rough": {"jpg": {"url": "https://example.test/wood_1k_rough.jpg", "size": 2000}},
        },
    }
    selected = choose_diffuse_file(tree, max_bytes=10000)
    assert selected is not None
    assert selected["url"].endswith("wood_1k_diffuse.jpg")


def test_diffuse_selector_rejects_only_technical_maps():
    tree = {
        "1k": {
            "nor_gl": {"png": {"url": "https://example.test/stone_nor_gl.png", "size": 1000}},
            "rough": {"jpg": {"url": "https://example.test/stone_rough.jpg", "size": 1000}},
        }
    }
    assert choose_diffuse_file(tree, max_bytes=5000) is None


def test_diffuse_selector_respects_size_limit():
    tree = {
        "1k": {
            "Diffuse": {"png": {"url": "https://example.test/large_diffuse.png", "size": 20000}}
        }
    }
    assert choose_diffuse_file(tree, max_bytes=10000) is None
