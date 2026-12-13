import asyncio
import json
from types import SimpleNamespace
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.events import DataReceived, StreamEnded, TrailersReceived

from app import s3_server
from app.control import AssistantControl
from app.native import _field, _frame, _frames, _fields

# The real function; asyncSetUp stubs the module attribute for transport tests.
REAL_SILENCE_ALARMS = s3_server._silence_alarms


class S3TransportTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.control = AssistantControl(Path(self.temp.name) / "assistant-silenced")
        self.wake = _frame(_field(62724734, _field(1, b"fLaCwake")))
        self.patchers = [
            patch.object(s3_server, "DATA_DIR", Path(self.temp.name)),
            patch.object(s3_server, "SILENCE", 0.03),
            patch.object(s3_server, "log"),
            patch.object(s3_server, "_finish_output"),
            patch.object(s3_server, "CONTROL", self.control),
            # Voice turns also ask the assistant to silence alarms; transport
            # tests that fake the assistant expect only their own requests.
            patch.object(s3_server, "_silence_alarms"),
        ]
        for patcher in self.patchers:
            patcher.start()
        self.server = s3_server.Server()
        self.listener = await asyncio.start_server(self.server.handle, "127.0.0.1", 0)
        port = self.listener.sockets[0].getsockname()[1]
        self.reader, self.writer = await asyncio.open_connection("127.0.0.1", port)
        self.client = H2Connection(H2Configuration(client_side=True))
        self.client.initiate_connection()
        self.client.send_headers(1, [
            (":method", "POST"), (":scheme", "https"),
            (":authority", s3_server.S3_HOST),
            (":path", "/speech.s3.S3StubbyClientConnectorService/S3Bidi"),
            ("content-type", "application/grpc"),
        ])
        self.writer.write(self.client.data_to_send())

    async def asyncTearDown(self):
        self.writer.close()
        await self.writer.wait_closed()
        self.listener.close()
        await self.listener.wait_closed()
        await asyncio.sleep(0.01)
        for patcher in reversed(self.patchers):
            patcher.stop()
        self.temp.cleanup()

    async def read_response(self):
        body = bytearray()
        trailers = {}
        while True:
            data = await asyncio.wait_for(self.reader.read(65536), 2)
            self.assertTrue(data, "server closed before gRPC trailers")
            ended = False
            for event in self.client.receive_data(data):
                if isinstance(event, DataReceived):
                    body.extend(event.data)
                    self.client.acknowledge_received_data(event.flow_controlled_length, event.stream_id)
                elif isinstance(event, TrailersReceived):
                    trailers = dict(event.headers)
                elif isinstance(event, StreamEnded):
                    ended = True
            self.writer.write(self.client.data_to_send())
            await self.writer.drain()
            if ended:
                return bytes(body), trailers

    async def test_bidi_response_exceeds_window_without_request_end(self):
        # An initial settings pause must not consume the voice request.
        self.client.send_data(1, _frame(_field(4, 0)))
        self.writer.write(self.client.data_to_send())
        await asyncio.sleep(0.08)
        audio = b"fLaC" + bytes(16)
        request = self.wake + _frame(_field(293101, _field(1, audio))) + _frame(_field(3, 1))
        expected = bytes(range(256)) * 700
        with patch.object(s3_server, "_run_query", return_value=("test", expected, {})) as query:
            self.client.send_data(1, request, end_stream=False)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
            self.assertEqual(body, expected)
            self.assertEqual(trailers[b"grpc-status"], b"0")
            query.assert_called_once()
            self.assertEqual(query.call_args.args[0], audio)

    async def test_settings_only_request_gets_valid_empty_grpc_response(self):
        self.client.send_data(1, _frame(_field(4, 0)), end_stream=True)
        self.writer.write(self.client.data_to_send())
        body, trailers = await self.read_response()
        self.assertEqual(body, b"")
        self.assertEqual(trailers[b"grpc-status"], b"0")

    async def test_live_cast_uploads_before_quiet_native_close(self):
        quiet = _frame(_field(1, b"quiet"))
        template = Path(self.temp.name) / "quiet.bin"
        template.write_bytes(quiet)
        first_chunk, committed = asyncio.Event(), asyncio.Event()

        async def capture(reader, writer):
            try:
                await reader.readuntil(b"\r\n\r\n")
                size = int(await reader.readline(), 16)
                self.assertEqual(await reader.readexactly(size + 2), b"\x01\x00" * 32 + b"\r\n")
                first_chunk.set()
                self.assertEqual(await reader.readexactly(5), b"0\r\n\r\n")
                committed.set()
            finally:
                writer.close()

        async with await asyncio.start_server(capture, "127.0.0.1", 0) as upstream:
            port = upstream.sockets[0].getsockname()[1]
            with patch.object(s3_server, "voice_live_enabled", return_value=True), \
                 patch.object(s3_server, "SILENCE", 5), \
                 patch.object(s3_server, "ENDPOINT_INTERVAL", .01), \
                 patch.object(s3_server, "ASSISTANT_URL", f"http://127.0.0.1:{port}"), \
                 patch.object(s3_server, "NO_SPEECH_TEMPLATE", template), \
                 patch.object(s3_server.endpoint, "decode_pcm", return_value=b"\x01\x00" * 32), \
                 patch.object(s3_server, "_run_query") as native:
                request = (_frame(_field(1, b"assistant")) + self.wake +
                           _frame(_field(293101, _field(1, b"fLaC" + bytes(16)))))
                self.client.send_data(1, request)
                self.writer.write(self.client.data_to_send())
                await asyncio.wait_for(first_chunk.wait(), 2)
                self.assertFalse(committed.is_set())
                self.client.send_data(1, _frame(_field(3, 1)))
                self.writer.write(self.client.data_to_send())
                body, trailers = await self.read_response()
                await asyncio.wait_for(committed.wait(), 2)
                self.assertTrue(body.endswith(quiet))
                self.assertEqual(trailers[b"grpc-status"], b"0")
                native.assert_not_called()

    async def test_settings_reply_is_served_from_local_capture(self):
        request = _frame(_field(1, b"assistant-settings")) + _frame(_field(3, 1))
        reply = _frame(_field(119658398, _field(2, b""))) + _frame(_field(1, 1))
        captures = Path(self.temp.name) / "streams"
        captures.mkdir()
        (captures / "known-req.bin").write_bytes(request)
        (captures / "known-resp.bin").write_bytes(reply)
        with patch.object(s3_server, "_run_query") as query:
            self.client.send_data(1, request, end_stream=True)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
        self.assertEqual(body, reply)
        self.assertEqual(trailers[b"grpc-status"], b"0")
        query.assert_not_called()

    async def test_first_voice_audio_silences_ringing_alarms_once(self):
        initial = _frame(_field(1, b"assistant"))
        audio = _frame(_field(293101, _field(1, b"fLaC" + bytes(16))))
        with patch.object(s3_server, "_silence_alarms") as silence, \
                patch.object(s3_server, "_run_query", return_value=("test", b"reply", {})):
            self.client.send_data(1, initial + self.wake + audio + audio + _frame(_field(3, 1)))
            self.writer.write(self.client.data_to_send())
            await self.read_response()
            await asyncio.sleep(0.05)
        silence.assert_called_once()

    async def test_settings_streams_never_silence_alarms(self):
        with patch.object(s3_server, "_silence_alarms") as silence:
            self.client.send_data(1, _frame(_field(1, b"assistant-settings")) + _frame(_field(4, 0)))
            self.writer.write(self.client.data_to_send())
            await asyncio.sleep(0.1)
        silence.assert_not_called()

    def test_silencing_failure_never_breaks_a_voice_turn(self):
        with patch.object(s3_server, "_assistant", side_effect=OSError("assistant down")):
            REAL_SILENCE_ALARMS("flow")  # must not raise
        with patch.object(s3_server, "_assistant", return_value={"silenced": 1}) as call:
            REAL_SILENCE_ALARMS("flow")
        self.assertEqual(call.call_args.args[0], "/timers/stop")
        self.assertEqual(call.call_args.kwargs["timeout"], 2)

    def test_speaker_is_recovered_from_the_proxys_port_record(self):
        peers = Path(self.temp.name) / "s3-peers"
        peers.mkdir()
        (peers / "49162").write_text("192.0.2.11\n")
        self.assertEqual(s3_server.speaker_for_peer(("127.0.0.1", 49162)), "192.0.2.11")
        self.assertIsNone(s3_server.speaker_for_peer(("127.0.0.1", 1)))
        self.assertIsNone(s3_server.speaker_for_peer(None))

    def test_the_speaker_is_sent_with_the_question(self):
        peers = Path(self.temp.name) / "s3-peers"
        peers.mkdir()
        (peers / "40000").write_text("192.0.2.11")
        writer = SimpleNamespace(get_extra_info=lambda name: ("127.0.0.1", 40000))
        s3_server.remember_speaker("flow-1", writer)
        sent = []
        def assistant(path, body, content_type, task_id=None, timeout=300):
            sent.append((path, json.loads(body) if body.startswith(b"{") else None))
            return {"text": "hey google volume half"} if path.startswith("/transcribe") \
                else {"audio_ogg_path": __file__}
        with patch.object(s3_server, "_assistant", side_effect=assistant):
            s3_server._prepare_query(b"audio", "flow-1", 5, [5], 0.0)
        answer = next(body for path, body in sent if path == "/answer")
        self.assertEqual(answer["speaker"], "192.0.2.11")
        self.assertEqual(answer["text"], "volume half")

    async def test_model_failure_returns_grpc_error(self):
        request = self.wake + _frame(_field(293101, _field(1, b"fLaC" + bytes(16))))
        with patch.object(s3_server, "_run_query", side_effect=RuntimeError("model failed")):
            self.client.send_data(1, request, end_stream=True)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
        self.assertEqual(body, b"")
        self.assertEqual(trailers[b"grpc-status"], b"13")

    async def test_heartbeats_continue_during_model_work(self):
        initial = _field(1, b"assistant") + _field(29735924, _field(1, 250))
        audio = _frame(_field(293101, _field(1, b"fLaC" + bytes(16))))
        gate = threading.Event()
        def generate(*args):
            gate.wait(2)
            return "test", b"native-reply", {}
        try:
            with patch.object(s3_server, "_run_query", side_effect=generate):
                self.client.send_data(1, _frame(initial) + self.wake + audio + _frame(_field(3, 1)))
                self.writer.write(self.client.data_to_send())
                await asyncio.sleep(.6)
                gate.set()
                body, trailers = await self.read_response()
            fields = [f for frame in _frames(body[:-len(b"native-reply")]) for f, w, v in _fields(frame)]
            self.assertGreaterEqual(fields.count(29737259), 2)
            self.assertEqual(trailers[b"grpc-status"], b"0")
        finally:
            gate.set()

    async def test_reset_cancels_assistant_worker(self):
        entered, release, cancelled = threading.Event(), threading.Event(), threading.Event()
        def generate(*args):
            entered.set()
            release.wait(2)
            return "test", b"reply", {}
        request = self.wake + _frame(_field(293101, _field(1, b"fLaC" + bytes(16))))
        try:
            with patch.object(s3_server, "_run_query", side_effect=generate), \
                 patch.object(s3_server, "_cancel_query", side_effect=lambda task_id: cancelled.set()) as cancel:
                self.client.send_data(1, request, end_stream=True)
                self.writer.write(self.client.data_to_send())
                self.assertTrue(await asyncio.to_thread(entered.wait, 1))
                self.client.reset_stream(1, error_code=8)
                self.writer.write(self.client.data_to_send())
                self.assertTrue(await asyncio.to_thread(cancelled.wait, 1))
                cancel.assert_called_once()
                self.assertEqual(len(cancel.call_args.args[0]), 32)
        finally:
            release.set()

    async def test_disconnect_after_delivery_does_not_cancel_success(self):
        request = self.wake + _frame(_field(293101, _field(1, b"fLaC" + bytes(16))))
        updating, release = threading.Event(), threading.Event()
        def finish(*args):
            updating.set()
            release.wait(2)
        try:
            with patch.object(s3_server, "_run_query", return_value=("test", b"reply", {})), \
                 patch.object(s3_server, "_finish_output", side_effect=finish), \
                 patch.object(s3_server, "_cancel_query") as cancel:
                self.client.send_data(1, request, end_stream=True)
                self.writer.write(self.client.data_to_send())
                body, trailers = await self.read_response()
                self.assertEqual(body, b"reply")
                self.assertTrue(await asyncio.to_thread(updating.wait, 1))
                self.writer.close()
                await self.writer.wait_closed()
                await asyncio.sleep(.05)
                cancel.assert_not_called()
        finally:
            release.set()

    async def test_client_waits_for_s3_heartbeat_before_audio(self):
        initial = _field(1, b"assistant") + _field(29735924, _field(1, 1000))
        self.client.send_data(1, _frame(initial))
        self.writer.write(self.client.data_to_send())
        received = bytearray()
        while not any(f == 29737259 for frame in _frames(received) for f, w, v in _fields(frame)):
            data = await asyncio.wait_for(self.reader.read(65536), 2)
            for event in self.client.receive_data(data):
                if isinstance(event, DataReceived):
                    received.extend(event.data)
                    self.client.acknowledge_received_data(event.flow_controlled_length, 1)
            self.writer.write(self.client.data_to_send())
        fields = [field for frame in _frames(received) for field in _fields(frame)]
        self.assertTrue(any(f == 1253625 for f, w, v in fields))
        heartbeat = next(v for f, w, v in fields if f == 29737259 and w == 2)
        self.assertEqual(_fields(heartbeat)[0], (1, 0, 0))
        audio = b"fLaC" + bytes(16)
        request = self.wake + _frame(_field(293101, _field(1, audio))) + _frame(_field(3, 1))
        with patch.object(s3_server, "_run_query", return_value=("test", b"reply", {})):
            self.client.send_data(1, request)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
        self.assertEqual(body, b"reply")
        self.assertEqual(trailers[b"grpc-status"], b"0")
        captures = list(Path(self.temp.name).glob("streams/*-req.bin"))
        self.assertEqual(captures[0].read_bytes(), _frame(initial) + request)

    def stop_events(self, body):
        events = []
        body = bytes(body)
        if body.endswith(b"native-reply"):
            body = body[:-len(b"native-reply")]
        for frame in _frames(body):
            for field, wire, value in _fields(frame):
                if field == 1253625 and wire == 2:
                    for subfield, subwire, control in _fields(value):
                        if subfield == 2 and subwire == 2:
                            events.append(_fields(control)[0][2])
        return events

    async def test_endpoint_stops_recording_and_replies_while_upload_is_open(self):
        audio = _frame(_field(293101, _field(1, b"fLaC" + bytes(16))))
        finished = threading.Event()
        # The no-new-data fallback must not be what ends this turn.
        with patch.object(s3_server, "SILENCE", 30), \
             patch.object(s3_server.endpoint, "decode_pcm", return_value=b""), \
             patch.object(s3_server.endpoint, "frame_levels", return_value=[-40.0] * 33), \
             patch.object(s3_server.endpoint, "decide",
                          return_value=(s3_server.endpoint.SPEECH_END, 1.5)), \
             patch.object(s3_server, "_run_query", return_value=("test", b"native-reply", {})) as query, \
             patch.object(s3_server, "_finish_output", side_effect=lambda *args, **kwargs: finished.set()) as finish:
            # The device keeps its upload open, as the live Nest does.
            self.client.send_data(1, _frame(_field(1, b"assistant")) + self.wake + audio)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
            self.assertTrue(await asyncio.to_thread(finished.wait, 1))
        self.assertEqual(self.stop_events(body)[-1], 3)
        self.assertTrue(body.endswith(b"native-reply"))
        self.assertLess(body.rindex(_field(1, 3)), body.rindex(b"native-reply"))
        self.assertEqual(trailers[b"grpc-status"], b"0")
        query.assert_called_once()
        self.assertFalse(query.call_args.args[-1], "a fresh hotword turn is processed normally")
        finish.assert_called_once()
        timing = finish.call_args.kwargs
        self.assertEqual(timing["speech_to_native_ms"] - timing["endpoint_to_native_ms"], 1800)

    async def test_follow_on_closes_before_upload_end_without_any_inference(self):
        template = Path(self.temp.name) / "nospeech.bin"
        template.write_bytes(_frame(_field(124211619, _field(1, 1))))
        audio = _frame(_field(293101, _field(1, b"fLaC" + bytes(16))))
        with patch.object(s3_server, "NO_SPEECH_TEMPLATE", template), \
             patch.object(s3_server, "SILENCE", 30), \
             patch.object(s3_server.endpoint, "decode_pcm") as decode, \
             patch.object(s3_server, "_assistant") as assistant, \
             patch.object(s3_server, "_run_query") as query:
            self.client.send_data(1, _frame(_field(1, b"assistant")) + audio)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
        self.assertEqual(body, template.read_bytes())
        decode.assert_not_called()
        assistant.assert_not_called()
        self.assertTrue(body.endswith(template.read_bytes()))
        self.assertEqual(trailers[b"grpc-status"], b"0")
        query.assert_not_called()

    async def test_fresh_hotword_after_follow_on_works_on_same_connection(self):
        template = Path(self.temp.name) / "nospeech.bin"
        template.write_bytes(_frame(_field(124211619, _field(1, 1))))
        query_audio = _frame(_field(293101, _field(1, b"fLaC" + bytes(16))))
        with patch.object(s3_server, "NO_SPEECH_TEMPLATE", template), \
             patch.object(s3_server, "_run_query", return_value=("test", b"fresh-reply", {})) as query:
            self.client.send_data(1, _frame(_field(1, b"assistant")) + query_audio)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
            self.assertEqual(body, template.read_bytes())
            query.assert_not_called()
            self.client.end_stream(1)
            self.client.send_headers(3, [
                (":method", "POST"), (":scheme", "https"),
                (":authority", s3_server.S3_HOST),
                (":path", "/speech.s3.S3StubbyClientConnectorService/S3Bidi"),
                ("content-type", "application/grpc"),
            ])
            self.client.send_data(3, _frame(_field(1, b"assistant")) + self.wake
                                  + query_audio + _frame(_field(3, 1)), end_stream=True)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
        self.assertTrue(body.endswith(b"fresh-reply"))
        self.assertEqual(trailers[b"grpc-status"], b"0")
        query.assert_called_once()

    async def test_fragmented_hotword_is_not_rejected_before_query_audio(self):
        with patch.object(s3_server, "_run_query", return_value=("test", b"fresh-reply", {})) as query:
            self.client.send_data(1, _frame(_field(1, b"assistant")) + self.wake[:8])
            self.writer.write(self.client.data_to_send())
            await asyncio.sleep(.06)
            query.assert_not_called()
            self.client.send_data(1, self.wake[8:])
            self.writer.write(self.client.data_to_send())
            # Receiving only hotword audio must not trigger the query debounce.
            await asyncio.sleep(.06)
            self.assertFalse(any(c.args[0] == "s3_quiet_close" for c in s3_server.log.call_args_list))
            self.client.send_data(1, _frame(_field(293101, _field(1, b"fLaC" + bytes(16))))
                                  + _frame(_field(3, 1)), end_stream=True)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
        self.assertTrue(body.endswith(b"fresh-reply"))
        self.assertEqual(trailers[b"grpc-status"], b"0")
        query.assert_called_once()

    def test_follow_on_worker_guard_skips_transcription(self):
        with patch.object(s3_server, "_assistant") as assistant:
            self.assertIsNone(s3_server._prepare_query(b"audio", "task", 5, [5], 0, follow_on=True))
        assistant.assert_not_called()

    async def test_empty_transcript_closes_quietly_instead_of_empty_reply(self):
        template = Path(self.temp.name) / "nospeech.bin"
        template.write_bytes(_frame(_field(124211619, _field(1, 1))))
        request = (_frame(_field(1, b"assistant"))
                   + _frame(_field(62724734, _field(1, b"fLaCwake")))
                   + _frame(_field(293101, _field(1, b"fLaC" + bytes(16)))) + _frame(_field(3, 1)))
        with patch.object(s3_server, "NO_SPEECH_TEMPLATE", template), \
             patch.object(s3_server, "_run_query", return_value=None) as query:
            self.client.send_data(1, request)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
        self.assertTrue(body.endswith(template.read_bytes()))
        self.assertEqual(trailers[b"grpc-status"], b"0")
        self.assertFalse(query.call_args.args[-1], "hotword turn is not a follow-on")

    async def test_silenced_turns_reply_before_audio_and_resume_on_same_connection(self):
        template = Path(self.temp.name) / "nospeech.bin"
        quiet = _frame(_field(124211619, _field(1, 1)))
        template.write_bytes(quiet)
        self.control.set_silenced(True)
        with patch.object(s3_server, "NO_SPEECH_TEMPLATE", template), \
             patch.object(s3_server, "_run_query", return_value=("test", b"reply", {})) as query:
            for stream in (1, 3):
                if stream != 1:
                    self.client.send_headers(stream, [
                        (":method", "POST"), (":scheme", "https"),
                        (":authority", s3_server.S3_HOST),
                        (":path", "/speech.s3.S3StubbyClientConnectorService/S3Bidi"),
                        ("content-type", "application/grpc"),
                    ])
                # No audio, utterance-end frame or upload EOF: reply immediately.
                self.client.send_data(stream, _frame(_field(1, b"assistant")))
                self.writer.write(self.client.data_to_send())
                body, trailers = await self.read_response()
                self.assertEqual(body, quiet)
                self.assertEqual(trailers[b"grpc-status"], b"0")
                self.client.end_stream(stream)
            query.assert_not_called()
            self.control.set_silenced(False)
            self.client.send_headers(5, [
                (":method", "POST"), (":scheme", "https"),
                (":authority", s3_server.S3_HOST),
                (":path", "/speech.s3.S3StubbyClientConnectorService/S3Bidi"),
                ("content-type", "application/grpc"),
            ])
            self.client.send_data(5, _frame(_field(1, b"assistant")) + self.wake
                                  + _frame(_field(293101, _field(1, b"fLaC" + bytes(16))))
                                  + _frame(_field(3, 1)), end_stream=True)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
            self.assertTrue(body.endswith(b"reply"))
            self.assertEqual(trailers[b"grpc-status"], b"0")
            query.assert_called_once()

    async def test_silencing_preserves_settings_replies(self):
        self.control.set_silenced(True)
        request = _frame(_field(1, b"assistant-settings")) + _frame(_field(3, 1))
        reply = _frame(_field(1, 1))
        with patch.object(s3_server, "control_reply", return_value=reply), \
             patch.object(s3_server, "_run_query") as query:
            self.client.send_data(1, request, end_stream=True)
            self.writer.write(self.client.data_to_send())
            body, trailers = await self.read_response()
        self.assertEqual(body, reply)
        self.assertEqual(trailers[b"grpc-status"], b"0")
        query.assert_not_called()


if __name__ == "__main__":
    unittest.main()
