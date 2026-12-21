"""Robot-side v1 client. Standard library only, compatible with Jetson Python 3.6."""
import json
import urllib.error
import urllib.request


class APIError(Exception):
    def __init__(self, status, body):
        self.status, self.body = status, body
        super().__init__(body.get('message', str(status)))


class Client:
    def __init__(self, url, key, timeout=5):
        self.url, self.key, self.timeout = url.rstrip('/'), key, timeout

    def call(self, path, body=None, method=None):
        headers = {'Authorization': 'Bearer '+self.key}
        if body is not None:
            headers['Content-Type'] = 'application/json'
        req = urllib.request.Request(self.url+'/api/v1'+path,
            data=None if body is None else json.dumps(body).encode('utf-8'),
            headers=headers, method=method or ('GET' if body is None else 'POST'))
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                data = json.load(exc)
            except (ValueError, UnicodeDecodeError):
                data = {'message': 'API 오류 '+str(exc.code)}
            raise APIError(exc.code, data)

    def upload(self, path, data, params, content_type='image/jpeg'):
        """12/11: raw file body (failure photo) with its fields in the query string."""
        from urllib.parse import urlencode
        req = urllib.request.Request(self.url+'/api/v1'+path+'?'+urlencode(params), data=data,
            headers={'Authorization': 'Bearer '+self.key, 'Content-Type': content_type}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=max(self.timeout, 15)) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                body = json.load(exc)
            except (ValueError, UnicodeDecodeError):
                body = {'message': 'API 오류 '+str(exc.code)}
            raise APIError(exc.code, body)
