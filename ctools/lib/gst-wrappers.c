// gcc -shared -fPIC libgstshim.c -o libgstshim.so \
/* $(pkg-config --cflags --libs gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0) */

#include <gst/gst.h>
#include <gst/app/gstappsrc.h>
#include <stdint.h>
#include <string.h>

static GstElement *pipeline = NULL;
static GstElement *appsrc   = NULL;
static GstBus     *bus      = NULL;

#define API __attribute__((visibility("default")))

API int gstshim_init(
    const char *outfile,
    int width,
    int height,
    const char *color_format
) {
    gst_init(NULL, NULL);

    gchar *desc = g_strdup_printf(
        "appsrc name=src is-live=true format=time do-timestamp=false "
        "caps=video/x-raw,format=\"%s\",width=%d,height=%d,framerate=0/1 ! "
        "videoconvert ! mpph264enc"
        "! h264parse ! mp4mux faststart=true ! filesink location=\"%s\"",
        color_format, width, height, outfile
    );

    GError *err = NULL;
    pipeline = gst_parse_launch(desc, &err);
    g_free(desc);
    if (!pipeline || err) {
        if (err) g_error_free(err);
        return -1;
    }

    appsrc = gst_bin_get_by_name(GST_BIN(pipeline), "src");
    if (!appsrc) return -2;

    // Не копим слишком много в appsrc
    g_object_set(appsrc, "block", TRUE, "max-bytes", 10*1024*1024, NULL);

    GstStateChangeReturn sret = gst_element_set_state(pipeline, GST_STATE_PLAYING);
    if (sret == GST_STATE_CHANGE_FAILURE) {
        g_printerr("Failed to set PLAYING\n");
        return -3;
    }
    bus = gst_element_get_bus(pipeline);
    return 0;
}

// Подаём готовый I420 кадр с кастомными PTS/DTS/Duration (нс).
API int gstshim_push_frame(const uint8_t *data, uint32_t size,
                           uint64_t pts_ns, uint64_t dts_ns)
{
    if (!appsrc) return -10;

    GstBuffer *buffer = gst_buffer_new_allocate(NULL, size, NULL);
    if (!buffer) return -11;

    GstMapInfo map;
    if (!gst_buffer_map(buffer, &map, GST_MAP_WRITE)) {
        gst_buffer_unref(buffer);
        return -12;
    }
    memcpy(map.data, data, size);
    gst_buffer_unmap(buffer, &map);

    GST_BUFFER_PTS(buffer)      = (GstClockTime)pts_ns;
    GST_BUFFER_DTS(buffer)      = (GstClockTime)dts_ns;
    GST_BUFFER_DURATION(buffer) = GST_CLOCK_TIME_NONE;

    GstFlowReturn ret = gst_app_src_push_buffer(GST_APP_SRC(appsrc), buffer);
    return (ret == GST_FLOW_OK) ? 0 : (int)ret;
}

API int gstshim_finalize() {
    if (!pipeline) return 0;

    // EOS
    if (appsrc) gst_app_src_end_of_stream(GST_APP_SRC(appsrc));

    if (bus) {
        GstMessage *msg = gst_bus_timed_pop_filtered(
            bus, 5 * GST_SECOND, GST_MESSAGE_EOS | GST_MESSAGE_ERROR
        );
        if (msg) gst_message_unref(msg);
    }

    gst_element_set_state(pipeline, GST_STATE_NULL);
    if (bus) { gst_object_unref(bus); bus = NULL; }
    if (appsrc) { gst_object_unref(appsrc); appsrc = NULL; }
    if (pipeline) { gst_object_unref(pipeline); pipeline = NULL; }
    return 0;
}
