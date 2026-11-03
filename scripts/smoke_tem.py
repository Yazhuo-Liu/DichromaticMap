"""Exercise the real HRTEM preview worker, image downloads and cancellation."""

import argparse
import json
import mimetypes
from pathlib import Path
import sys

import numpy as np


def check_tem_preview(page, output):
    """Drive production controls and compare WASM output with the shared core."""
    from dichromatic_map.tem import simulate_tem_preview

    page.wait_for_function("typeof currentPattern === 'function' && currentPattern()")
    page.evaluate("""async () => {
      state.lattice='FCC'; state.axis='110'; state.lattice2=null; state.axis2=null; state.ratio=1;
      resetSelections(); await loadMetadata(true);
      state.angle=22; state.scale=.4; state.center=[.2,-.1]; state.displayRotation=19;
      state.nearEnabled=false; state.regions=[true,true,true,true];
      rebuildLayers(); updateSummary(); renderRequest(); await waitForCurrentRender(); draw();
      const NativeWorker=window.Worker;
      window.__temSmoke={workers:[],requests:[],messages:[],results:[],main:worker};
      window.Worker=class extends NativeWorker {
        constructor(url,options) {
          super(url,options);
          this.tem=String(url).endsWith('tem_worker.js');
          if (this.tem) {
            __temSmoke.workers.push(this);
            this.addEventListener('message',({data})=>{
              __temSmoke.messages.push({id:data.id,type:data.type,stage:data.stage});
              if (data.type==='result') {
                const result=data.result;
                if (!(result.intensity instanceof ArrayBuffer) || !(result.png instanceof ArrayBuffer) || !(result.npz instanceof ArrayBuffer))
                  throw Error('TEM result did not transfer its typed pixel and export buffers');
                __temSmoke.results.push(result);
              }
              if (__temSmoke.cancelOnCalculating && data.type==='progress' && data.stage==='calculating') {
                __temSmoke.cancelOnCalculating=false;
                document.getElementById('tem-cancel').click();
              }
            });
          }
        }
        postMessage(message,transfer) {
          if (this.tem) __temSmoke.requests.push(JSON.parse(JSON.stringify(message)));
          return super.postMessage(message,transfer);
        }
        terminate() { this.terminated=true; return super.terminate(); }
      };
      document.getElementById('tem-section').open=true;
    }""")
    page.locator("#tem-open").click()
    page.locator("#tem-pixels").select_option("128")
    page.locator("#tem-element-2").fill("Fe")
    page.locator("#tem-source").select_option("boundary1")
    page.locator("#tem-run").click()
    assert "First select B1 and B2" in page.locator("#tem-status").inner_text()
    assert page.evaluate("__temSmoke.workers.length") == 0, "Invalid GB input started an unnecessary worker"
    page.locator("#tem-source").select_option("grain1")

    def run_preview():
        before = page.evaluate("__temSmoke.results.length")
        page.locator("#tem-run").click()
        page.wait_for_function("""() => !document.getElementById('tem-run').disabled &&
          /Preview complete|TEM preview failed/.test(document.getElementById('tem-status').textContent)""")
        status = page.locator("#tem-status").inner_text()
        assert status.startswith("Preview complete"), status
        assert page.evaluate("__temSmoke.results.length") == before + 1
        return page.evaluate("""() => {
          const result=__temSmoke.results.at(-1);
          return {request:__temSmoke.requests.at(-1),width:result.width,height:result.height,
            intensity:Array.from(new Float32Array(result.intensity)),metadata:result.metadata};
        }""")

    def compare_native(result):
        request = result["request"]
        expected = simulate_tem_preview(request["structure"], request["parameters"])
        actual = np.array(result["intensity"], dtype=np.float32).reshape(result["height"], result["width"])
        assert actual.shape == expected.intensity.shape
        assert np.isfinite(actual).all() and np.all(actual >= 0)
        np.testing.assert_allclose(actual, expected.intensity, rtol=5e-6, atol=5e-6)
        np.testing.assert_allclose(result["metadata"]["pixel_size_angstrom"], expected.metadata["pixel_size_angstrom"], rtol=0, atol=1e-12)
        return actual, float(np.max(np.abs(actual - expected.intensity)))

    first = run_preview()
    first_image, first_error = compare_native(first)
    assert np.ptp(first_image) > 1e-4, "The preview painted no phase contrast"
    assert page.evaluate("__temSmoke.workers.length") == 1
    assert page.evaluate("__temSmoke.main === worker"), "TEM replaced the main pattern worker"
    assert page.evaluate("__temSmoke.messages.some(message => message.stage==='loading') && __temSmoke.messages.some(message => message.stage==='calculating')")
    with page.expect_download() as saved:
        page.locator("#tem-save-data").click()
    data_path = output / "hrtem-preview.npz"
    saved.value.save_as(data_path)
    with np.load(data_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["intensity"], first_image)
        assert json.loads(str(archive["metadata"])) == first["metadata"]
    with page.expect_download() as saved:
        page.locator("#tem-save-png").click()
    png_path = output / "hrtem-preview.png"
    saved.value.save_as(png_path)
    png_delta = page.evaluate("""async bytes => {
      const image=await createImageBitmap(new Blob([new Uint8Array(bytes)],{type:'image/png'}));
      const target=document.getElementById('tem-image');
      if (image.width!==target.width || image.height!==target.height) throw Error('TEM PNG lost its pixel dimensions');
      const copy=document.createElement('canvas'); copy.width=image.width; copy.height=image.height;
      const context=copy.getContext('2d'); context.drawImage(image,0,0); image.close();
      const png=context.getImageData(0,0,copy.width,copy.height).data;
      const display=target.getContext('2d').getImageData(0,0,target.width,target.height).data;
      let largest=0;
      for (let index=0;index<png.length;index++) {
        if (index%4===3 && (png[index]!==255 || display[index]!==255)) throw Error('TEM PNG unexpectedly has transparent pixels');
        largest=Math.max(largest,Math.abs(png[index]-display[index]));
      }
      return largest;
    }""", list(png_path.read_bytes()))
    assert png_delta <= 1, "Downloaded PNG does not match the displayed image"
    page.screenshot(path=str(output / "hrtem-desktop.png"))

    # Editing either the main pattern or lens controls cannot change the
    # already computed/downloadable scientific snapshot.
    page.evaluate("async () => { changeAngle(24); await waitForCurrentRender(); }")
    page.locator("#tem-defocus").fill("-150")
    assert "Settings changed" in page.locator("#tem-status").inner_text()
    assert "θ 22.0000°" in page.locator("#tem-result-info").inner_text()
    with page.expect_download() as saved:
        page.locator("#tem-save-data").click()
    retained_path = output / "hrtem-retained.npz"
    saved.value.save_as(retained_path)
    assert retained_path.read_bytes() == data_path.read_bytes()
    current = run_preview()
    current_image, _ = compare_native(current)
    assert current["request"]["structure"]["angle_deg"] == 24
    assert current["request"]["parameters"]["defocus_angstrom"] == -150
    assert not np.allclose(first_image, current_image)
    assert page.evaluate("__temSmoke.workers.length") == 1, "Each preview unnecessarily recreated its runtime"

    page.evaluate("() => { state.visibleLayers=[new Set(),new Set()]; rebuildLayers(); draw(); }")
    hidden = run_preview()
    np.testing.assert_array_equal(np.array(hidden["intensity"], dtype=np.float32), current_image.ravel())

    # Different crystal structures, viewing axes, lattice constants and local
    # shifts must survive the snapshot and the standalone preview worker.
    page.evaluate("""async () => {
      state.lattice='FCC'; state.axis='110'; state.lattice2='BCC'; state.axis2='100'; state.ratio=.82;
      resetSelections(); await loadMetadata(true);
      state.angle=17; state.scale=.4; state.center=[.2,-.1]; state.displayRotation=23;
      state.deformations=[[[1.01,.02],[0,1]],[[1,0],[0,1]]];
      state.translations=[[.1,-.2],[0,0]];
      state.grainDisplacements=[[],[{delta:[.2,-.1],bounds:[-.5,.5,-.5,.5]}]];
      state.boundary=[[-1,0],[1,0]]; state.visibleLayers=[new Set(),new Set()];
      rebuildLayers(); updateSummary(); renderRequest(); await waitForCurrentRender(); draw();
    }""")
    page.locator("#tem-source").select_option("grain2")
    second = run_preview()
    _, second_error = compare_native(second)
    page.locator("#tem-source").select_option("boundary2")
    interface = run_preview()
    interface_image, boundary_error = compare_native(interface)
    assert interface["request"]["parameters"]["source"] == "boundary"
    assert interface["request"]["parameters"]["arrangement"] == 2

    # Cancel on the worker's genuine calculating event. The computational
    # worker is terminated; a subsequent ordinary render still completes.
    page.evaluate("""() => {
      __temSmoke.cancelOnCalculating=true;
      document.getElementById('tem-pixels').value='512';
      document.getElementById('tem-form').requestSubmit();
    }""")
    page.wait_for_function("document.getElementById('tem-status').textContent.startsWith('Preview cancelled') && !document.getElementById('tem-run').disabled")
    assert page.evaluate("__temSmoke.workers.at(-1).terminated === true")
    page.evaluate("async () => { changeAngle(18); await waitForCurrentRender(); }")
    assert page.evaluate("__temSmoke.main === worker && currentPattern()")
    page.evaluate("""() => {
      document.getElementById('tem-form').requestSubmit();
      document.getElementById('tem-close').click();
    }""")
    page.wait_for_function("!document.getElementById('tem-dialog').open && __temSmoke.workers.at(-1).terminated === true")
    page.locator("#tem-open").click()
    page.locator("#tem-source").select_option("grain1")
    page.locator("#tem-pixels").select_option("128")
    retried = run_preview()
    compare_native(retried)
    page.evaluate("""() => {
      const before=document.getElementById('tem-image').toDataURL();
      const retired=__temSmoke.workers[0];
      retired.onmessage({data:{id:__temSmoke.requests.at(-1).id,type:'error',message:'late retired worker error'}});
      retired.onmessage({data:{id:__temSmoke.requests.at(-1).id,type:'result',result:__temSmoke.results[0]}});
      if (before!==document.getElementById('tem-image').toDataURL() || !document.getElementById('tem-status').textContent.startsWith('Preview complete'))
        throw Error('A cancelled worker replaced the current preview');
    }""")

    viewport = page.viewport_size
    page.set_viewport_size({"width": 390, "height": 780})
    page.locator("#tem-save-png").scroll_into_view_if_needed()
    mobile = page.evaluate("""() => {
      const dialog=document.getElementById('tem-dialog'), rect=dialog.getBoundingClientRect();
      const button=document.getElementById('tem-save-png').getBoundingClientRect();
      if (rect.left<0 || rect.right>innerWidth+.5 || dialog.scrollWidth>dialog.clientWidth+1 || button.top<0 || button.bottom>innerHeight)
        throw Error('TEM controls or exports escape the mobile viewport');
      return {width:rect.width,scrollWidth:dialog.scrollWidth,clientWidth:dialog.clientWidth};
    }""")
    page.screenshot(path=str(output / "hrtem-mobile.png"))
    page.locator("#tem-close").scroll_into_view_if_needed()
    page.locator("#tem-close").click()
    page.set_viewport_size(viewport)
    page.evaluate("async () => { await waitForCurrentRender(); }")
    return {"shape": list(first_image.shape), "contrastRange": float(np.ptp(first_image)),
            "maxNativeWasmError": max(first_error, second_error, boundary_error),
            "pngMaximumGrayDifference": png_delta, "hiddenLayers": "unchanged physical specimen",
            "sources": ["grain1", "grain2", "boundary2"], "snapshot": "retained across edits",
            "cancel": "dedicated worker terminated; main renderer recovered", "retry": "completed",
            "mobile": mobile, "boundaryContrastRange": float(np.ptp(interface_image))}


def main():
    from smoke_browser import prepare_runtime, serve
    from playwright.sync_api import sync_playwright

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=root / "site" / "_build")
    parser.add_argument("--runtime-cache", type=Path, default=root / ".cache" / "pyodide")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--chromium")
    parser.add_argument("--output", type=Path, default=root / ".cache" / "tem-smoke")
    args = parser.parse_args()
    site, output = args.site.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(site / "vendor" / "dichromatic_map.zip"))
    base, runtime, assets = prepare_runtime(site, args.runtime_cache.resolve(), offline=args.offline)
    errors = []
    with serve(site) as origin, sync_playwright() as playwright:
        options = {"headless": True, "args": ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]}
        if args.chromium:
            options["executable_path"] = args.chromium
        browser = playwright.chromium.launch(**options)
        context = browser.new_context(viewport={"width": 1440, "height": 900}, service_workers="block")
        context.set_default_timeout(60000)

        def cached_asset(route):
            name = route.request.url.removeprefix(base)
            if name not in assets:
                errors.append("Unexpected runtime asset: " + name)
                route.abort()
                return
            content_type = "text/javascript" if name.endswith((".js", ".mjs")) else mimetypes.guess_type(name)[0] or "application/octet-stream"
            route.fulfill(body=(runtime / name).read_bytes(), content_type=content_type,
                          headers={"access-control-allow-origin": "*"})

        context.route(base + "**", cached_asset)
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(origin + "/use.html")
            report = check_tem_preview(page, output)
            assert not errors, errors
            (output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("Real HRTEM worker, Native/WASM pixels, PNG/NPZ, cancellation and mobile controls passed.")
        except Exception:
            page.screenshot(path=str(output / "failure.png"), full_page=True)
            (output / "failure.txt").write_text(page.locator("#tem-status").inner_text() + "\n" + "\n".join(errors), encoding="utf-8")
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    main()
