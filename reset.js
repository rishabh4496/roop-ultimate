module.exports = {
  run: [
    {
      method: "fs.rm",
      params: {
        path: "app/env"
      }
    },
    {
      method: "fs.rm",
      params: {
        path: "react-ui/node_modules"
      }
    },
    // The production build is what the backend actually serves, so leaving it
    // behind means a "reset" app still boots the old UI. Remove it with the
    // dependencies that produced it.
    {
      method: "fs.rm",
      params: {
        path: "react-ui/dist"
      }
    },
    {
      method: "fs.rm",
      params: {
        path: "react-ui-v2/node_modules"
      }
    },
    {
      method: "fs.rm",
      params: {
        path: "react-ui-v2/dist"
      }
    },
    {
      method: "fs.rm",
      params: {
        path: "react-ui-v3/node_modules"
      }
    },
    {
      method: "fs.rm",
      params: {
        path: "react-ui-v3/dist"
      }
    },
    {
      method: "fs.rm",
      params: {
        path: ".pinokio-install-complete.json"
      }
    },
    {
      method: "fs.rm",
      params: {
        path: ".pinokio-install-ready.json"
      }
    },
    {
      method: "fs.rm",
      params: {
        path: ".pinokio-install-incomplete.json"
      }
    }
  ]
}

